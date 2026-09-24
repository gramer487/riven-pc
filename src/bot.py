"""
Discord bot for the Riven Price Checker (ML-based).

Context menu: Right-click image → Apps → Price Check Riven (OCR-based)
              Right-click image → Apps → Beta Test Price (OCR + model pricing)
Slash command: /stats — show how many rivens have been submitted
"""

import os
import io
import re
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import discord
from discord import app_commands
from dotenv import load_dotenv
import requests

# Sibling imports
from ocr import process_riven_image, init_ocr
from collected_db import init_db as init_collected_db, insert_submission, get_user_stats, get_global_stats, insert_price_check
from inference import predict_price
from grading import GradeCalculator

_grader = GradeCalculator()

# Thread pool for running blocking OCR/model calls without stalling the event loop
_executor = ThreadPoolExecutor(max_workers=2)

# ── User whitelist ─────────────────────────────────────────────────────────────

_ALLOWED_USERS_PATH = Path(__file__).parent.parent / "data" / "allowed_users.json"

def _load_allowed_users() -> set:
    """Load allowed user IDs from JSON. Returns empty set if file missing/corrupt."""
    try:
        with open(_ALLOWED_USERS_PATH, "r") as f:
            data = json.load(f)
            return set(data.get("user_ids", []))
    except Exception:
        return set()

def _is_allowed(interaction: discord.Interaction) -> bool:
    """Check if the interaction user is in the whitelist."""
    user_id = str(interaction.user.id)
    allowed = _load_allowed_users()
    return user_id in allowed

def _save_allowed_users(user_ids: set) -> None:
    """Persist the allowed user ID set to allowed_users.json."""
    data = {"user_ids": sorted(user_ids)}
    with open(_ALLOWED_USERS_PATH, "w") as f:
        json.dump(data, f, indent=2)

def _is_owner(interaction: discord.Interaction) -> bool:
    """Owner check — the OWNERUID from .env can always manage /auth."""
    owner_id = os.getenv("OWNERUID")
    return bool(owner_id) and str(interaction.user.id) == owner_id.strip()


# ── Executor helpers (blocking calls wrapped for asyncio) ────────────────────

def _ocr_and_predict(image_bytes: bytes) -> dict:
    """Run OCR + pricing model in thread pool. Returns {ocr, price} dict."""
    ocr_result = process_riven_image(image_bytes)

    if "error" in ocr_result or not ocr_result.get("weapon"):
        return {"ocr": ocr_result, "price": None}

    # Convert OCR result to pricing format
    pos_entries = []
    for p in ocr_result.get("positives", []):
        api_name = p.get("api_name")
        value = p.get("value")
        if api_name and value is not None:
            pos_entries.append({"api_name": api_name, "value": value})

    neg = ocr_result.get("negative")
    neg_entry = None
    if neg and neg.get("api_name") and neg.get("value") is not None:
        neg_entry = {"api_name": neg["api_name"], "value": neg["value"]}

    rolls = ocr_result.get("rolls") or 0
    rank = min(int(ocr_result.get("mod_rank") or ocr_result.get("rank_from_dots") or 8), 8)

    try:
        price_result = predict_price(
            ocr_result["weapon"], pos_entries, neg_entry, rolls=rolls, rank=rank,
        )
    except Exception as e:
        price_result = {"error": str(e)}

    return {"ocr": ocr_result, "price": price_result}


def _fetch_wfm_and_predict(auction_id: str) -> dict:
    """Fetch warframe.market auction by ID and predict its price.

    Returns {weapon, pos_entries, neg_entry, rank, rolls, listed_price, price}.
    """
    url = f"https://api.warframe.market/v1/auctions/entry/{auction_id}"
    resp = requests.get(url, timeout=15)
    if resp.status_code != 200:
        return {"error": f"WFM API returned {resp.status_code}"}

    data = resp.json()
    auction = data.get("payload", {}).get("auction")
    if not auction:
        return {"error": "Auction not found"}

    item = auction.get("item", {})
    weapon = item.get("weapon_url_name", "")
    riven_name = item.get("name", "")          # e.g. "Croni-acritor"
    auction_id = auction.get("id", "")          # for building the WFM link
    attrs = item.get("attributes", [])
    rank = item.get("mod_rank", 8)
    rolls = item.get("re_rolls", 0)
    listed_price = auction.get("buyout_price") or auction.get("starting_price", 0)
    owner = auction.get("owner", {})
    seller_name = owner.get("ingame_name", "Unknown")
    seller_rep = owner.get("reputation", 0)

    pos_entries = []
    neg_entry = None
    for a in attrs:
        entry = {"api_name": a["url_name"], "value": a["value"]}
        if a["positive"]:
            pos_entries.append(entry)
        else:
            neg_entry = entry

    try:
        price_result = predict_price(
            weapon, pos_entries, neg_entry, rolls=rolls, rank=min(int(rank), 8),
        )
    except Exception as e:
        price_result = {"error": str(e)}

    return {
        "weapon": weapon,
        "riven_name": riven_name,
        "auction_id": auction_id,
        "auction_url": f"https://warframe.market/auction/{auction_id}",
        "pos_entries": pos_entries,
        "neg_entry": neg_entry,
        "rank": rank,
        "rolls": rolls,
        "listed_price": listed_price,
        "seller_name": seller_name,
        "seller_rep": seller_rep,
        "price": price_result,
    }


# ── OCR Context Menu & Modal ──────────────────────────────────────────────────

def _build_ocr_summary(ocr_result: dict) -> str:
    """Build a human-readable summary of OCR results for the modal."""
    if "error" in ocr_result:
        return "OCR failed to read any text from the image."

    lines = []

    weapon = ocr_result.get("weapon")
    if weapon:
        lines.append(f"**Weapon:** {weapon.title()}")
    else:
        lines.append("**Weapon:** not detected")

    positives = ocr_result.get("positives", [])
    if positives:
        for i, p in enumerate(positives, 1):
            name = p.get("api_name") or p.get("ocr_name", "?")
            lines.append(f"**Pos {i}:** +{_format_stat_value(p)} {name.replace('_', ' ').title()}")
    else:
        lines.append("**Positives:** none detected")

    neg = ocr_result.get("negative")
    if neg:
        name = neg.get("api_name") or neg.get("ocr_name", "?")
        if neg.get("_faction_multiplier") is not None:
            lines.append(f"**Neg:** {_format_stat_value(neg)} {name.replace('_', ' ').title()}")
        else:
            lines.append(f"**Neg:** -{_format_stat_value(neg)} {name.replace('_', ' ').title()}")
    else:
        lines.append("**Negative:** none detected")

    rolls = ocr_result.get("rolls")
    if rolls is not None:
        lines.append(f"**Rolls:** {rolls}")

    mr = ocr_result.get("mr")
    if mr is not None:
        lines.append(f"**MR:** {mr}")

    confidence = ocr_result.get("confidence_score", ocr_result.get("avg_confidence", 0))
    lines.append(f"**Confidence Score:** {confidence:.0%}")

    if ocr_result.get("needs_review"):
        reasons = "\n".join(f"• {r}" for r in ocr_result.get("review_reasons", []))
        lines.append(f"\n⚠️ **Needs Review:**\n{reasons}")

    return "\n".join(lines)


# Common stat display names users will recognize.
# Maps API name → human-readable label (used for corrections field defaults).
_STAT_DISPLAY_NAMES = {
    "critical_chance": "Critical Chance",
    "critical_damage": "Critical Damage",
    "multishot": "Multishot",
    "base_damage_/_melee_damage": "Damage",
    "fire_rate_/_attack_speed": "Fire Rate / Attack Speed",
    "range": "Range",
    "toxin_damage": "Toxin",
    "heat_damage": "Heat",
    "cold_damage": "Cold",
    "electric_damage": "Electric",
    "status_chance": "Status Chance",
    "status_duration": "Status Duration",
    "punch_through": "Punch Through",
    "reload_speed": "Reload Speed",
    "magazine_capacity": "Magazine Capacity",
    "zoom": "Zoom",
    "weapon_recoil": "Recoil",
    "ammo_maximum": "Ammo Maximum",
    "projectile_speed": "Projectile Speed",
    "finisher_damage": "Finisher Damage",
    "initial_combo": "Initial Combo",
    "combo_duration": "Combo Duration",
    "heavy_attack_efficiency": "Heavy Attack Efficiency",
    "impact_damage": "Impact",
    "puncture_damage": "Puncture",
    "slash_damage": "Slash",
    "damage_vs_grineer": "Damage vs Grineer",
    "damage_vs_corpus": "Damage vs Corpus",
    "damage_vs_infested": "Damage vs Infested",
    "chance_to_gain_extra_combo_count": "Combo Count Chance",
    "critical_chance_on_slide_attack": "Slide Crit",
}


def _format_stat_value(stat_entry: dict) -> str:
    """Format a stat value for display. Faction damage shows as multiplier (x0.58)."""
    val = stat_entry.get("value", "?")
    if stat_entry.get("_faction_multiplier") is not None:
        return f"x{stat_entry['_faction_multiplier']}"
    return f"{val}%"


def _stat_display_name(api_name: str) -> str:
    """Convert an API stat name to a human-readable label."""
    if not api_name:
        return "???"
    # Check the display-name map first
    if api_name in _STAT_DISPLAY_NAMES:
        return _STAT_DISPLAY_NAMES[api_name]
    # Fallback: replace underscores with spaces, title case
    return api_name.replace("_", " ").title()


def _build_corrections_default(ocr_result: dict) -> str:
    """Build a compact editable corrections text from OCR results.

    Users see human-readable names and can type common abbreviations:
        # Edit any value that's wrong, then submit
        weapon=torid
        +Critical Chance=187.5
        +Critical Damage=120.0
        -Zoom=45.0
        rolls=14
        mr=16

    You can use short names too: cc, cd, ms, dmg, as, etc.
    """
    if "error" in ocr_result:
        return (
            "# OCR failed — enter stats below, one per line:\n"
            "#   weapon=name\n"
            "#   +stat name=value\n"
            "#   -stat name=value\n"
            "#   rolls=N\n"
            "#   mr=N\n"
            "# Common abbreviations: cc, cd, ms, dmg, tox, heat, cold, elec,\n"
            "#   imp, punc, slash, sc, sd, pt, rls, mag, zoom, range, as, fr\n"
        )

    lines = [
        "# Edit any incorrect value, then submit.",
        "# Stat names can be shortened (cc, cd, ms, dmg, etc).",
        "# Lines starting with # are ignored.",
    ]

    weapon = ocr_result.get("weapon")
    lines.append(f"weapon={weapon}" if weapon else "weapon=???")

    for p in ocr_result.get("positives", []):
        api_name = p.get("api_name") or p.get("ocr_name", "?")
        display = _stat_display_name(api_name)
        lines.append(f"+{display}={_format_stat_value(p)}")

    neg = ocr_result.get("negative")
    if neg:
        api_name = neg.get("api_name") or neg.get("ocr_name", "?")
        display = _stat_display_name(api_name)
        lines.append(f"-{display}={_format_stat_value(neg)}")

    rolls = ocr_result.get("rolls")
    lines.append(f"rolls={rolls}" if rolls is not None else "rolls=?")

    mr = ocr_result.get("mr")
    lines.append(f"mr={mr}" if mr is not None else "mr=?")

    return "\n".join(lines)


def _did_user_edit_corrections(submitted: str, default: str) -> bool:
    """Check if the user actually edited the corrections field."""
    # Strip comments and whitespace, compare content
    def normalize(text: str) -> str:
        lines = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if line and not line.startswith("#"):
                lines.append(line)
        return "\n".join(lines)
    return normalize(submitted) != normalize(default)


class ValuationModal(discord.ui.Modal):
    """Modal for user to review OCR results and submit their valuation."""

    def __init__(self, ocr_result: dict, image_url: str):
        title = "Price Check Riven"
        super().__init__(title=title)

        self.ocr_result = ocr_result
        self.image_url = image_url

        # OCR summary — pre-filled paragraph so the user can see what
        # was detected before they submit their valuation
        summary = _build_ocr_summary(ocr_result)
        self.ocr_summary = discord.ui.TextInput(
            label="OCR Results (verify below)",
            default=summary[:4000] if summary else "OCR failed — no results",
            required=False,
            max_length=4000,
            style=discord.TextStyle.paragraph,
        )
        self.add_item(self.ocr_summary)

        # Corrections — pre-filled with OCR stats in editable format
        self._corrections_default = _build_corrections_default(ocr_result)
        self.corrections = discord.ui.TextInput(
            label="Corrections (edit if OCR is wrong)",
            default=self._corrections_default[:4000],
            required=False,
            max_length=4000,
            style=discord.TextStyle.paragraph,
            placeholder="Edit any incorrect values above, then submit",
        )
        self.add_item(self.corrections)

        # Valuation field
        self.valuation = discord.ui.TextInput(
            label="Your Valuation",
            placeholder="e.g. trash, trash+150, 4500, 12000",
            required=True,
            max_length=100,
            style=discord.TextStyle.short,
        )
        self.add_item(self.valuation)

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)

        user_valuation = self.valuation.value.strip()
        user_id = str(interaction.user.id)
        username = str(interaction.user)

        # Only store corrections if the user actually edited the defaults
        corrections_text = self.corrections.value.strip()
        has_corrections = _did_user_edit_corrections(
            corrections_text, self._corrections_default
        )

        # Save to database
        row_id = insert_submission(
            user_id=user_id,
            username=username,
            user_valuation=user_valuation,
            ocr_result=self.ocr_result,
            image_url=self.image_url,
            server_id=str(interaction.guild_id) if interaction.guild_id else None,
            channel_id=str(interaction.channel_id),
            corrections_raw=corrections_text if has_corrections else None,
        )

        # Build confirmation embed
        embed = discord.Embed(
            title="Riven Submitted",
            description=f"Valuation: **{user_valuation}**",
            color=0xFF3366,
        )
        embed.add_field(name="Submission ID", value=str(row_id), inline=True)

        weapon = self.ocr_result.get("weapon")
        if weapon:
            embed.add_field(name="Weapon", value=weapon.title(), inline=True)

        if has_corrections:
            embed.add_field(
                name="Corrections",
                value="✅ User-provided corrections saved",
                inline=False,
            )

        if self.ocr_result.get("needs_review"):
            embed.add_field(
                name="Status",
                value="⚠️ Flagged for manual review",
                inline=False,
            )

        # Show user stats
        stats = get_user_stats(user_id)
        embed.set_footer(text=f"You've submitted {stats['total']} riven(s) | Thanks for contributing!")

        await interaction.followup.send(embed=embed, ephemeral=True)


class OCRResultsView(discord.ui.View):
    """View with a button to open the valuation modal."""

    def __init__(self, ocr_result: dict, image_url: str):
        super().__init__(timeout=600)  # 10 minutes
        self.ocr_result = ocr_result
        self.image_url = image_url

    @discord.ui.button(
        label="Submit Valuation",
        style=discord.ButtonStyle.primary,
        emoji="💰",
    )
    async def submit_valuation(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        modal = ValuationModal(self.ocr_result, self.image_url)
        await interaction.response.send_modal(modal)

    async def on_timeout(self):
        """Disable the button after timeout."""
        for item in self.children:
            item.disabled = True


class RawDataView(discord.ui.View):
    """View with a button to show raw OCR data."""

    def __init__(self, ocr_result: dict):
        super().__init__(timeout=600)
        self.ocr_result = ocr_result

    @discord.ui.button(
        label="View Raw OCR",
        style=discord.ButtonStyle.secondary,
        emoji="🔍",
    )
    async def view_raw(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return

        ocr = self.ocr_result
        lines = []

        # Raw text blocks
        raw_lines = ocr.get("ocr_raw_lines", [])
        if raw_lines:
            lines.append("**Raw OCR Lines:**")
            lines.append("```")
            for idx, text in enumerate(raw_lines):
                lines.append(f"{idx:2d}  {text}")
            lines.append("```")

        # Merged stat lines
        stat_lines = ocr.get("ocr_raw_stat_lines", [])
        if stat_lines:
            lines.append("**Merged Stat Lines:**")
            lines.append("```")
            for idx, text in enumerate(stat_lines):
                lines.append(f"{idx:2d}  {text}")
            lines.append("```")

        # Confidence
        lines.append(f"OCR Confidence: {ocr.get('avg_confidence', 0):.1%}")
        lines.append(f"Dual-Pass Agreement: {ocr.get('dual_pass_agreement', 0):.0%}")

        output = "\n".join(lines)
        if len(output) > 2000:
            output = output[:1990] + "\n```\n... (truncated)"

        await interaction.response.send_message(output, ephemeral=True)

    async def on_timeout(self):
        for item in self.children:
            item.disabled = True


class WfmRawView(discord.ui.View):
    """View with a button to show raw WFM auction data."""

    def __init__(self, result: dict):
        super().__init__(timeout=600)
        self.result = result

    @discord.ui.button(
        label="View Raw Data",
        style=discord.ButtonStyle.secondary,
        emoji="🔍",
    )
    async def view_raw(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return

        r = self.result
        lines = []
        lines.append("**Auction Data:**")
        lines.append("```")
        lines.append(f"Weapon:     {r.get('weapon', '?')}")
        lines.append(f"Listed:     {r.get('listed_price', 0):,}p")
        lines.append(f"Seller:     {r.get('seller_name', '?')}")
        lines.append(f"Rolls:      {r.get('rolls', 0)}")
        lines.append(f"Rank:       {r.get('rank', 8)}")
        lines.append("```")

        pos = r.get("pos_entries", [])
        neg = r.get("neg_entry")
        if pos or neg:
            lines.append("**Attributes:**")
            lines.append("```")
            for p in pos:
                api = p.get("api_name", "?")
                val = p.get("value", 0)
                lines.append(f"  +{val}% {api}")
            if neg:
                api = neg.get("api_name", "?")
                val = neg.get("value", 0)
                lines.append(f"  -{val}% {api}")
            lines.append("```")

        price = r.get("price", {})
        if price:
            lines.append(f"Via: {price.get('via', '?')}")
            lines.append(f"Range: {price.get('confidence_low', 0):,} – "
                        f"{price.get('confidence_high', 0):,}p")

        output = "\n".join(lines)
        await interaction.response.send_message(output, ephemeral=True)

    async def on_timeout(self):
        for item in self.children:
            item.disabled = True


def _build_ocr_embed(ocr_result: dict) -> discord.Embed:
    """Build a Discord embed showing OCR results."""
    if "error" in ocr_result:
        return discord.Embed(
            title="OCR Failed",
            description="Could not read any text from the image. Please try a clearer screenshot.",
            color=0xFF4444,
        )

    needs_review = ocr_result.get("needs_review", False)
    color = 0xFFAA00 if needs_review else 0xFF3366

    weapon = ocr_result.get("weapon", "Unknown")
    embed = discord.Embed(
        title=f"Riven: {weapon.title() if weapon else 'Unknown Weapon'}",
        color=color,
    )

    # Stats
    stat_lines = []
    for p in ocr_result.get("positives", []):
        name = p.get("api_name") or p.get("ocr_name", "?")
        stat_lines.append(f"+{_format_stat_value(p)} {name.replace('_', ' ').title()}")

    neg = ocr_result.get("negative")
    if neg:
        name = neg.get("api_name") or neg.get("ocr_name", "?")
        if neg.get("_faction_multiplier") is not None:
            stat_lines.append(f"{_format_stat_value(neg)} {name.replace('_', ' ').title()}")
        else:
            stat_lines.append(f"-{_format_stat_value(neg)} {name.replace('_', ' ').title()}")

    if stat_lines:
        embed.add_field(
            name="Detected Stats",
            value="\n".join(stat_lines),
            inline=False,
        )

    # Details
    details = []
    rolls = ocr_result.get("rolls")
    if rolls is not None:
        details.append(f"Rolls: {rolls}")
    mr = ocr_result.get("mr")
    if mr is not None:
        details.append(f"MR: {mr}")
    confidence = ocr_result.get("confidence_score", ocr_result.get("avg_confidence", 0))
    details.append(f"Confidence: {confidence:.0%}")

    embed.add_field(name="Details", value=" | ".join(details), inline=True)

    # Review warnings
    if ocr_result.get("review_reasons"):
        reasons = "\n".join(f"• {r}" for r in ocr_result["review_reasons"])
        embed.add_field(
            name="⚠️ Review Notes" if needs_review else "ℹ️ Notes",
            value=reasons,
            inline=False,
        )

    embed.set_footer(text="Click 'Submit Valuation' below to price this riven")
    return embed


# ── Beta Price Embed ─────────────────────────────────────────────────────────

def _compute_grade_letters(weapon: str, pos_entries: list, neg_entry: dict | None,
                           rank: int) -> dict:
    """Get grade letter for each stat using multi-variant grading.

    Returns
    -------
    {
        "grades": {api_name: grade_letter},
        "best_variant": str | None,   # variant with least error%
        "best_error": float | None,   # total error% for best variant
    }
    """
    attributes = []
    for p in pos_entries:
        api_name = p.get("api_name", "")
        if api_name and p.get("value") is not None:
            attributes.append({"url_name": api_name, "value": p["value"], "positive": True})
    if neg_entry and neg_entry.get("api_name") and neg_entry.get("value") is not None:
        attributes.append({"url_name": neg_entry["api_name"], "value": abs(neg_entry["value"]), "positive": False})

    if not attributes or not weapon:
        return {"grades": {}, "best_variant": None, "best_error": None}

    auction = {"item": {"weapon_url_name": weapon, "attributes": attributes, "mod_rank": rank}}
    try:
        result = _grader.calculate_grades_all_variants(auction)
    except Exception:
        return {"grades": {}, "best_variant": None, "best_error": None}

    if not result or not result.get("grades"):
        # Fall back to single-variant grading
        try:
            grades = _grader.calculate_grades(auction)
            return {
                "grades": {g["url_name"]: g["grade_letter"] for g in grades if g.get("grade_letter")},
                "best_variant": None,
                "best_error": None,
            }
        except Exception:
            return {"grades": {}, "best_variant": None, "best_error": None}

    return {
        "grades": {g["url_name"]: g["grade_letter"] for g in result["grades"] if g.get("grade_letter")},
        "best_variant": result.get("best_variant"),
        "best_error": result.get("best_error"),
    }


def _build_stat_lines(pos_entries: list, neg_entry: dict | None,
                      grade_lookup: dict) -> list:
    """Build formatted stat lines with grade letters for Discord embeds."""
    lines = []
    for p in pos_entries:
        api = p.get("api_name", "?")
        name = _stat_display_name(api)
        grade = grade_lookup.get(api, "")
        grade_str = f" `[{grade}]`" if grade else ""
        lines.append(f"+{_format_stat_value(p)} {name}{grade_str}")

    if neg_entry:
        api = neg_entry.get("api_name", "?")
        name = _stat_display_name(api)
        grade = grade_lookup.get(api, "")
        grade_str = f" `[{grade}]`" if grade else ""
        if neg_entry.get("_faction_multiplier") is not None:
            lines.append(f"{_format_stat_value(neg_entry)} {name}{grade_str}")
        else:
            lines.append(f"-{_format_stat_value(neg_entry)} {name}{grade_str}")
    return lines


def _build_beta_price_embed(ocr_result: dict, image_url: str = None,
                            price_result: dict = None):
    """Build a Discord embed with OCR results + ML price estimate.

    Returns (embed, view) tuple. Embed shows image thumbnail, stats with
    grades, and OCR detail. View provides a "View Raw OCR" button.
    """
    if "error" in ocr_result:
        return discord.Embed(
            title="OCR Failed",
            description="Could not read any text from the image. Please try a clearer screenshot.",
            color=0xFF4444,
        ), None

    weapon = ocr_result.get("weapon")
    if not weapon:
        return discord.Embed(
            title="Weapon Not Detected",
            description="Could not identify the weapon. Try a clearer screenshot.",
            color=0xFF4444,
        ), None

    # Convert OCR result to pricing format
    pos_entries = []
    for p in ocr_result.get("positives", []):
        api_name = p.get("api_name")
        value = p.get("value")
        if api_name and value is not None:
            pos_entries.append({"api_name": api_name, "value": value})

    neg = ocr_result.get("negative")
    neg_entry = None
    if neg and neg.get("api_name") and neg.get("value") is not None:
        neg_entry = {"api_name": neg["api_name"], "value": neg["value"]}

    rolls = ocr_result.get("rolls") or 0
    rank = ocr_result.get("mr") or ocr_result.get("rank_from_dots") or 8
    rank = min(int(rank), 8)

    # Run pricing model (or use provided result)
    if price_result is None:
        try:
            price_result = predict_price(
                weapon, pos_entries, neg_entry, rolls=rolls, rank=rank,
            )
        except Exception as e:
            return discord.Embed(
                title="Pricing Error",
                description=f"Could not price this riven: {e}",
                color=0xFF4444,
            ), None
    elif "error" in price_result:
        return discord.Embed(
            title="Pricing Error",
            description=f"Could not price this riven: {price_result['error']}",
            color=0xFF4444,
        ), None

    price = price_result["price"]
    low = price_result["confidence_low"]
    high = price_result["confidence_high"]
    via = price_result.get("via", "unknown")

    # Color: red-pink for model estimate, grey for trash floor
    ocr_conf = ocr_result.get("confidence_score", 0)
    if via not in ("model", "model_graded"):
        color = 0x888888  # grey — trash floor
    elif ocr_conf >= 0.95:
        color = 0xFF3366  # rose-red — high confidence
    elif ocr_conf >= 0.85:
        color = 0xFFAA00  # amber — medium
    else:
        color = 0xFF3366  # rose-red — review needed

    # Price range subtitle
    subtitle = f"{low:,.0f} – {high:,.0f} <:plat:1529110615828725760>"
    if via not in ("model", "model_graded"):
        subtitle += "\n*(trash floor)*"

    # Stat summary with grade letters + best variant detection
    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")
    best_error = grade_info.get("best_error")

    # Use best variant for title if available and different from OCR weapon
    display_weapon = best_variant or weapon.replace("_", " ").title()
    embed = discord.Embed(
        title=f"{display_weapon}",
        description=f"### {price:,.0f} <:plat:1529110615828725760>\n{subtitle}",
        color=color,
    )

    # Image thumbnail
    if image_url:
        embed.set_thumbnail(url=image_url)

    stat_lines = _build_stat_lines(pos_entries, neg_entry, grade_lookup)

    if stat_lines:
        embed.add_field(
            name="Stats",
            value="\n".join(stat_lines),
            inline=False,
        )

    # Details row
    details = []
    if rolls:
        details.append(f"Rolls: {rolls}")
    details.append(f"MR: {rank}")
    details.append(f"OCR: {ocr_conf:.0%}")
    details.append(f"Via: {via}")
    if best_error is not None:
        details.append(f"Err: {best_error:.1f}%")
    if best_variant and best_variant != weapon.replace("_", " ").title():
        details.append(f"Var: {best_variant}")

    embed.add_field(name="Details", value=" | ".join(details), inline=False)

    # Review warnings
    if ocr_result.get("review_reasons"):
        reasons = "\n".join(f"• {r}" for r in ocr_result["review_reasons"])
        embed.add_field(
            name="⚠️ Review Notes" if ocr_result.get("needs_review") else "ℹ️ Notes",
            value=reasons,
            inline=False,
        )

    embed.set_footer(text="Beta — prices are estimates, not guarantees")

    # Build view with raw data button
    view = RawDataView(ocr_result)
    return embed, view


def _build_wfm_price_embed(result: dict):
    """Build embed for /price wfm — model price vs listed price.

    Returns (embed, view) tuple.
    """
    if "error" in result:
        return discord.Embed(
            title="Error",
            description=result["error"],
            color=0xFF4444,
        ), None

    weapon = result.get("weapon", "?")
    riven_name = result.get("riven_name", "")
    auction_url = result.get("auction_url", "")
    pos_entries = result.get("pos_entries", [])
    neg_entry = result.get("neg_entry")
    listed_price = result.get("listed_price", 0)
    seller_name = result.get("seller_name", "?")
    rank = result.get("rank", 8)
    rolls = result.get("rolls", 0)
    price_result = result.get("price", {})

    if "error" in price_result:
        return discord.Embed(
            title="Pricing Error",
            description=price_result["error"],
            color=0xFF4444,
        ), None

    model_price = price_result["price"]
    low = price_result["confidence_low"]
    high = price_result["confidence_high"]
    via = price_result.get("via", "unknown")

    # Color: rose-red if model close to listed, amber if moderate gap, red if far
    if listed_price > 0:
        ratio = model_price / max(listed_price, 1)
        if 0.5 <= ratio <= 2.0:
            color = 0xFF3366  # rose-red — in range
        elif 0.25 <= ratio <= 4.0:
            color = 0xFFAA00  # amber
        else:
            color = 0xFF4444  # red — big gap
    else:
        color = 0x888888

    subtitle = f"{low:,.0f} – {high:,.0f} <:plat:1529110615828725760>"

    # Stat summary with grade letters + best variant detection
    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")
    best_error = grade_info.get("best_error")

    # Title: "Guandao Croni-acritor" with hyperlink to WFM auction
    display_weapon = best_variant or weapon.replace("_", " ").title()
    title = f"{display_weapon} {riven_name}".strip() if riven_name else display_weapon
    embed = discord.Embed(
        title=title,
        url=auction_url or None,
        description=f"### {model_price:,.0f} <:plat:1529110615828725760>\n{subtitle}",
        color=color,
    )

    # Listed price
    if listed_price > 0:
        gap_pct = (model_price / listed_price - 1) * 100
        gap_str = f"{gap_pct:+.0f}%" if abs(gap_pct) >= 1 else "≈"
        embed.add_field(
            name="Listed",
            value=f"**{listed_price:,.0f}** <:plat:1529110615828725760>  ({gap_str})\n"
                  f"Seller: {seller_name}",
            inline=True,
        )
    stat_lines = _build_stat_lines(pos_entries, neg_entry, grade_lookup)

    if stat_lines:
        embed.add_field(
            name="Stats",
            value="\n".join(stat_lines),
            inline=False,
        )

    # Details
    details = [f"Rolls: {rolls}", f"MR: {rank}", f"Via: {via}"]
    if best_error is not None:
        details.append(f"Err: {best_error:.1f}%")
    if best_variant and best_variant != weapon.replace("_", " ").title():
        details.append(f"Var: {best_variant}")
    embed.add_field(name="Details", value=" | ".join(details), inline=False)

    embed.set_footer(text="Model estimate only — ignores listed price")

    # View with raw data button
    view = WfmRawView(result)
    return embed, view


def _build_grade_embed(ocr_result: dict, image_url: str = None):
    """Build a Discord embed showing only the riven's stat grades.

    Returns (embed, view) tuple — view is always None (no buttons).
    """
    if "error" in ocr_result:
        return discord.Embed(
            title="OCR Failed",
            description="Could not read any text from the image. Please try a clearer screenshot.",
            color=0xFF4444,
        ), None

    weapon = ocr_result.get("weapon")
    if not weapon:
        return discord.Embed(
            title="Weapon Not Detected",
            description="Could not identify the weapon. Try a clearer screenshot.",
            color=0xFF4444,
        ), None

    # Convert OCR result to grading format
    pos_entries = []
    for p in ocr_result.get("positives", []):
        api_name = p.get("api_name")
        value = p.get("value")
        if api_name and value is not None:
            pos_entries.append({"api_name": api_name, "value": value})

    neg = ocr_result.get("negative")
    neg_entry = None
    if neg and neg.get("api_name") and neg.get("value") is not None:
        neg_entry = {"api_name": neg["api_name"], "value": neg["value"]}

    rank = min(int(ocr_result.get("mod_rank") or ocr_result.get("mr")
                   or ocr_result.get("rank_from_dots") or 8), 8)

    # Grade letters + best variant detection
    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")

    display_weapon = best_variant or weapon.replace("_", " ").title()
    embed = discord.Embed(title=display_weapon, color=0x3498DB)

    if image_url:
        embed.set_thumbnail(url=image_url)

    stat_lines = _build_stat_lines(pos_entries, neg_entry, grade_lookup)
    if stat_lines:
        embed.add_field(
            name="Grades",
            value="\n".join(stat_lines),
            inline=False,
        )

    return embed, None


# ── Main Bot ──────────────────────────────────────────────────────────────────

def main():
    project_root = os.path.dirname(os.path.dirname(__file__))
    env_path = os.path.join(project_root, ".env")
    load_dotenv(env_path)

    token = os.getenv("DISCORD_TOKEN")
    if not token:
        print("Error: DISCORD_TOKEN not found in .env")
        return

    intents = discord.Intents.default()
    intents.message_content = True  # Needed to read message attachments
    bot = discord.Client(intents=intents)
    tree = app_commands.CommandTree(bot)

    # Init databases
    init_collected_db()

    # Pre-download OCR model in background
    print("Pre-loading OCR model...")
    try:
        init_ocr()
    except Exception as e:
        print(f"  OCR init warning: {e}")

    # Pre-load pricing model
    print("Pre-loading pricing model...")
    try:
        predict_price(
            "torid",
            [{"api_name": "critical_chance", "value": 100.0}],
            {"api_name": "zoom", "value": 30.0},
            rolls=0,
            rank=8,
        )
        print("  Pricing model ready.")
    except Exception as e:
        print(f"  Pricing model init warning: {e}")

    @bot.event
    async def on_ready():
        await tree.sync()
        print(f"Logged in as {bot.user}. Slash commands and context menus synced.")

    # ── Slash command: /stats ──────────────────────────────────────────────

    @tree.command(name="stats", description="How many rivens have been price checked")
    @app_commands.describe(invisible="Only you can see the result (default: Yes)")
    async def stats_command(interaction: discord.Interaction, invisible: bool = True):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=invisible)

        stats = get_global_stats()

        embed = discord.Embed(
            title="Riven Price Checker Stats",
            color=0xFF3366,
        )

        embed.add_field(name="Total Rivens Submitted", value=str(stats["total"]), inline=True)
        embed.add_field(name="Needs Review", value=str(stats["needs_review"]), inline=True)
        embed.add_field(name="Unique Users", value=str(stats["unique_users"]), inline=True)

        await interaction.followup.send(embed=embed, ephemeral=invisible)

    # ── Slash command: /auth ───────────────────────────────────────────────

    @tree.command(name="auth", description="Manage authorized users (owner only)")
    @app_commands.describe(
        action="list / add / remove",
        user_id="Discord user ID to add or remove",
    )
    async def auth_command(
        interaction: discord.Interaction,
        action: Literal["list", "add", "remove"],
        user_id: str = None,
    ):
        if not _is_owner(interaction):
            await interaction.response.send_message(
                "You are not authorized to use this command.", ephemeral=True
            )
            return

        if action == "list":
            allowed = sorted(_load_allowed_users())
            if not allowed:
                await interaction.response.send_message(
                    "No authorized users.", ephemeral=True
                )
                return
            lines = "\n".join(allowed)
            await interaction.response.send_message(
                f"**Authorized users:**\n```{lines}```", ephemeral=True
            )
            return

        if not user_id or not user_id.strip().isdigit():
            await interaction.response.send_message(
                "You must provide a valid numeric user ID.", ephemeral=True
            )
            return

        uid = user_id.strip()
        allowed = _load_allowed_users()

        if action == "add":
            if uid in allowed:
                await interaction.response.send_message(
                    f"<@{uid}> ({uid}) is already authorized.", ephemeral=True
                )
                return
            allowed.add(uid)
            _save_allowed_users(allowed)
            await interaction.response.send_message(
                f"Added <@{uid}> ({uid}) to authorized users.", ephemeral=True
            )
        else:
            if uid not in allowed:
                await interaction.response.send_message(
                    f"{uid} is not in the authorized list.", ephemeral=True
                )
                return
            allowed.discard(uid)
            _save_allowed_users(allowed)
            await interaction.response.send_message(
                f"Removed {uid} from authorized users.", ephemeral=True
            )

    # ── Slash command: /price ───────────────────────────────────────────────

    price_group = app_commands.Group(
        name="price", description="Price a riven from a screenshot or warframe.market link"
    )

    @price_group.command(name="image", description="Price a riven from a screenshot (paste or link)")
    @app_commands.describe(
        image="Paste a riven screenshot",
        url="Or provide an image URL instead of pasting",
        invisible="Only you can see the result (default: Yes)",
    )
    async def price_image(
        interaction: discord.Interaction,
        image: discord.Attachment,
        url: str = None,
        invisible: bool = True,
    ):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=invisible, thinking=True)

        # Get image bytes from attachment or URL
        if image.content_type and image.content_type.startswith("image/"):
            try:
                image_bytes = await image.read()
            except Exception as e:
                await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=True)
                return
        elif url:
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code != 200:
                    await interaction.followup.send(
                        f"Failed to download image: HTTP {resp.status_code}", ephemeral=True,
                    )
                    return
                image_bytes = resp.content
            except Exception as e:
                await interaction.followup.send(f"Failed to download image: {e}", ephemeral=True)
                return
        else:
            await interaction.followup.send(
                "Please either paste an image or provide an image URL.", ephemeral=True,
            )
            return

        # Run OCR + prediction in thread pool
        try:
            result = await asyncio.get_event_loop().run_in_executor(
                _executor, _ocr_and_predict, image_bytes,
            )
        except Exception as e:
            await interaction.followup.send(f"Processing failed: {e}", ephemeral=True)
            return

        embed, view = _build_beta_price_embed(result["ocr"], image_url=image.url,
                                              price_result=result["price"])
        await interaction.followup.send(embed=embed, view=view)

        # Log to database
        if result.get("price") and "error" not in result["price"]:
            ocr = result["ocr"]
            pos_entries = []
            for p in ocr.get("positives", []):
                if p.get("api_name") and p.get("value") is not None:
                    pos_entries.append({"api_name": p["api_name"], "value": p["value"]})
            neg = ocr.get("negative")
            neg_entry = None
            if neg and neg.get("api_name") and neg.get("value") is not None:
                neg_entry = {"api_name": neg["api_name"], "value": neg["value"]}
            insert_price_check(
                source="image",
                price_result=result["price"],
                weapon=ocr.get("weapon"),
                pos_entries=pos_entries,
                neg_entry=neg_entry,
                rolls=ocr.get("rolls") or 0,
                rank=min(int(ocr.get("mr") or ocr.get("rank_from_dots") or 8), 8),
            )

    @price_group.command(name="wfm", description="Price a riven from a warframe.market auction link")
    @app_commands.describe(
        link="Full warframe.market auction URL",
        invisible="Only you can see the result (default: Yes)",
    )
    async def price_wfm(interaction: discord.Interaction, link: str, invisible: bool = True):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=invisible, thinking=True)

        # Extract auction ID from URL
        # Supports formats: /auction/HASH, /auction/HASH?..., /auction/HASH/something
        match = re.search(r"/auction/([a-f0-9]{24})", link)
        if not match:
            await interaction.followup.send(
                "Could not find an auction ID in that link. "
                "Expected format: `https://warframe.market/auction/<24-char hex id>`",
                ephemeral=True,
            )
            return

        auction_id = match.group(1)

        # Fetch from WFM API + predict in thread pool
        try:
            result = await asyncio.get_event_loop().run_in_executor(
                _executor, _fetch_wfm_and_predict, auction_id,
            )
        except Exception as e:
            await interaction.followup.send(f"Request failed: {e}", ephemeral=True)
            return

        if "error" in result and "price" not in result:
            await interaction.followup.send(f"Error: {result['error']}", ephemeral=True)
            return

        embed, view = _build_wfm_price_embed(result)
        await interaction.followup.send(embed=embed, view=view)

        # Log to database
        if result.get("price") and "error" not in result["price"]:
            insert_price_check(
                source="wfm",
                price_result=result["price"],
                weapon=result.get("weapon"),
                pos_entries=result.get("pos_entries", []),
                neg_entry=result.get("neg_entry"),
                rolls=result.get("rolls", 0),
                rank=result.get("rank", 8),
                wfm_listed_price=result.get("listed_price"),
                wfm_seller=result.get("seller_name"),
            )

    # Disabled (2026-09-24): pricing is dead after the Iceblade of Narin update.
    # Kept in code in case pricing comes back — /gradeimage replaces it.
    # tree.add_command(price_group)

    # ── Slash command: /gradeimage ─────────────────────────────────────────

    @tree.command(name="gradeimage", description="Grade a riven from a screenshot (no price)")
    @app_commands.describe(
        image="Paste a riven screenshot",
        url="Or provide an image URL instead of pasting",
        invisible="Only you can see the result (default: Yes)",
    )
    async def grade_image(
        interaction: discord.Interaction,
        image: discord.Attachment,
        url: str = None,
        invisible: bool = True,
    ):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=invisible, thinking=True)

        # Get image bytes from attachment or URL
        if image.content_type and image.content_type.startswith("image/"):
            try:
                image_bytes = await image.read()
            except Exception as e:
                await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=True)
                return
        elif url:
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code != 200:
                    await interaction.followup.send(
                        f"Failed to download image: HTTP {resp.status_code}", ephemeral=True,
                    )
                    return
                image_bytes = resp.content
            except Exception as e:
                await interaction.followup.send(f"Failed to download image: {e}", ephemeral=True)
                return
        else:
            await interaction.followup.send(
                "Please either paste an image or provide an image URL.", ephemeral=True,
            )
            return

        # Run OCR in thread pool (grading is computed in the embed builder)
        try:
            ocr_result = await asyncio.get_event_loop().run_in_executor(
                _executor, process_riven_image, image_bytes,
            )
        except Exception as e:
            await interaction.followup.send(f"Processing failed: {e}", ephemeral=True)
            return

        embed, _ = _build_grade_embed(ocr_result, image_url=image.url)
        await interaction.followup.send(embed=embed)

    # ── Context menu: Price Check Riven (right-click image) ─────────────────

    @tree.context_menu(name="Price Check Riven")
    async def price_check_riven(interaction: discord.Interaction, message: discord.Message):
        """Right-click on a message with a riven image → OCR → valuation."""
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)

        # Find an image attachment in the message
        image_attachment = None
        for att in message.attachments:
            if att.content_type and att.content_type.startswith("image/"):
                image_attachment = att
                break

        if not image_attachment:
            await interaction.followup.send(
                "No image found in this message. Right-click on a message containing a riven screenshot.",
                ephemeral=True,
            )
            return

        # Download image
        try:
            image_bytes = await image_attachment.read()
        except Exception as e:
            await interaction.followup.send(
                f"Failed to download image: {e}",
                ephemeral=True,
            )
            return

        # Run OCR
        ocr_result = process_riven_image(image_bytes)

        # Build embed and view
        embed = _build_ocr_embed(ocr_result)
        view = OCRResultsView(ocr_result, image_attachment.url)

        await interaction.followup.send(
            embed=embed,
            view=view,
            ephemeral=True,
        )

    # ── Context menu: Beta Test Price (OCR + model pricing) ──────────────────

    @tree.context_menu(name="Beta Test Price")
    async def beta_test_price(interaction: discord.Interaction, message: discord.Message):
        """Right-click image → OCR → XGBoost model → price estimate."""
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)

        # Find an image attachment in the message
        image_attachment = None
        for att in message.attachments:
            if att.content_type and att.content_type.startswith("image/"):
                image_attachment = att
                break

        if not image_attachment:
            await interaction.followup.send(
                "No image found in this message. Right-click on a message containing a riven screenshot.",
                ephemeral=True,
            )
            return

        # Download image
        try:
            image_bytes = await image_attachment.read()
        except Exception as e:
            await interaction.followup.send(
                f"Failed to download image: {e}",
                ephemeral=True,
            )
            return

        # Show a progress message since OCR can take a few seconds
        progress_msg = await interaction.followup.send(
            "Running OCR and pricing model...",
            ephemeral=True,
            wait=True,
        )

        # Run OCR + prediction together in thread pool (prediction may call API for trash)
        try:
            result = await asyncio.get_event_loop().run_in_executor(
                _executor, _ocr_and_predict, image_bytes,
            )
        except Exception as e:
            await progress_msg.edit(content=f"Processing failed: {e}")
            return

        # Build the price embed
        embed, view = _build_beta_price_embed(result["ocr"], image_attachment.url,
                                              price_result=result["price"])

        await progress_msg.edit(content=None, embed=embed, view=view)

        # Log to database
        if result.get("price") and "error" not in result["price"]:
            ocr = result["ocr"]
            pos_entries = []
            for p in ocr.get("positives", []):
                if p.get("api_name") and p.get("value") is not None:
                    pos_entries.append({"api_name": p["api_name"], "value": p["value"]})
            neg = ocr.get("negative")
            neg_entry = None
            if neg and neg.get("api_name") and neg.get("value") is not None:
                neg_entry = {"api_name": neg["api_name"], "value": neg["value"]}
            insert_price_check(
                source="beta_test",
                price_result=result["price"],
                weapon=ocr.get("weapon"),
                pos_entries=pos_entries,
                neg_entry=neg_entry,
                rolls=ocr.get("rolls") or 0,
                rank=min(int(ocr.get("mr") or ocr.get("rank_from_dots") or 8), 8),
            )

    bot.run(token)


if __name__ == "__main__":
    main()
