"""
Discord bot for the Riven Price Checker.

Context menu: Right-click image → Apps → Price Check Riven (OCR-based)
Slash command: /stats — show how many rivens have been submitted
Slash command: /gradeimage — grade a riven from a screenshot (no price)
Slash command: /appraise — grades + best mod slot via DPS simulation
"""

import os
import io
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
from collected_db import init_db as init_collected_db, insert_submission, get_user_stats, get_global_stats
from grading import GradeCalculator
import underframe
import underframe_sim
from trash_detector import detect_trash, fetch_cheapest_online

_grader = GradeCalculator()

# Thread pool for running blocking OCR/model calls without stalling the event loop
_executor = ThreadPoolExecutor(max_workers=2)

# Separate pool for DPS simulations — don't queue them behind OCR work
_sim_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sim")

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


def _compute_grade_letters(weapon: str, pos_entries: list, neg_entry: dict | None,
                           rank: int) -> dict:
    """Get grade letter for each stat using multi-variant grading.

    Returns
    -------
    {
        "grades": {api_name: (grade_letter, grade_pct)},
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
                "grades": {g["url_name"]: (g["grade_letter"], g.get("grade_pct"))
                           for g in grades if g.get("grade_letter")},
                "best_variant": None,
                "best_error": None,
            }
        except Exception:
            return {"grades": {}, "best_variant": None, "best_error": None}

    return {
        "grades": {g["url_name"]: (g["grade_letter"], g.get("grade_pct"))
                   for g in result["grades"] if g.get("grade_letter")},
        "best_variant": result.get("best_variant"),
        "best_error": result.get("best_error"),
    }


def _grade_suffix(grade_entry) -> str:
    """Suffix for a (grade_letter, grade_pct) entry: ' | +13.3% [S]'."""
    if not grade_entry:
        return ""
    letter, pct = grade_entry
    if pct is None:
        return f" `[{letter}]`"
    return f" | {pct:+.1f}% `[{letter}]`"


def _build_stat_lines(pos_entries: list, neg_entry: dict | None,
                      grade_lookup: dict) -> list:
    """Build formatted stat lines with grade letters for Discord embeds."""
    lines = []
    for p in pos_entries:
        api = p.get("api_name", "?")
        name = _stat_display_name(api)
        grade_entry = grade_lookup.get(api)
        if grade_entry is None:
            # grade dict is keyed by resolved name; raw alias (e.g. "damage"
            # -> base_damage_%2F_melee_damage) misses the direct lookup
            grade_entry = grade_lookup.get(_grader.resolve_stat(api))
        lines.append(f"+{_format_stat_value(p)} {name}{_grade_suffix(grade_entry)}")

    if neg_entry:
        api = neg_entry.get("api_name", "?")
        name = _stat_display_name(api)
        grade_entry = grade_lookup.get(api)
        if grade_entry is None:
            grade_entry = grade_lookup.get(_grader.resolve_stat(api))
        grade_str = _grade_suffix(grade_entry)
        val_str = _format_stat_value(neg_entry)
        if neg_entry.get("_faction_multiplier") is not None:
            lines.append(f"{val_str} {name}{grade_str}")
        else:
            # Display the card's sign: negatives like -zoom carry their own
            # minus, but the +recoil curse shows with a '+' on the card
            # (more recoil = worse), so it arrives as a positive value.
            value = neg_entry.get("value", 0)
            prefix = "+" if isinstance(value, (int, float)) and value > 0 else ""
            lines.append(f"{prefix}{val_str} {name}{grade_str}")
    return lines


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


# ── Appraise (grades + DPS slot sweep) ───────────────────────────────────────

def _appraise_sim(weapon: str, ocr_result: dict, build: dict | None = None,
                  fire_mode: str | None = None) -> dict:
    """Run the slot sweep in the sim pool; never raises."""
    if build is None:
        return {
            "ok": False,
            "reason": "no_build",
            "detail": (
                f"No community build for {weapon} on underframe.site — "
                "DPS appraisal skipped."
            ),
            "warnings": [],
        }
    try:
        return underframe_sim.appraise(weapon, ocr_result, build=build, fire_mode=fire_mode)
    except requests.RequestException:
        return {
            "ok": False,
            "reason": "sim_error",
            "detail": "Could not reach underframe.site — try again later.",
            "warnings": [],
        }
    except Exception as e:
        return {"ok": False, "reason": "sim_error", "detail": str(e), "warnings": []}


def _appraise_setup(weapon: str, ocr_result: dict) -> tuple[list, dict]:
    """Blocking: collect the candidate builds and run the initial sim.

    Returns (builds, sim); never raises. Only underframe.site community
    builds are offered — the generated fallback build is not. Builds are
    capped at 25 for the Discord dropdown.
    """
    try:
        builds = underframe.get_trusted_builds(weapon)[:25]
    except Exception:
        builds = []
    initial = builds[0] if builds else None
    return builds, _appraise_sim(weapon, ocr_result, build=initial)


def _build_title(build: dict, weapon: str) -> str:
    """The dropdown/title name for a build."""
    return build.get("name") or f"{weapon} — generated build"


class BuildSelectView(discord.ui.View):
    """Dropdown of the weapon's builds on the /appraise embed.

    Selecting a build re-runs the slot sweep for it and edits the
    message with the new verdicts.
    """

    def __init__(self, weapon: str, ocr_result: dict, builds: list,
                 current_index: int, image_url: str = None,
                 extra_button: discord.ui.Button = None, dev: bool = False,
                 fire_modes: list = None, fire_mode: str = None):
        super().__init__(timeout=300)
        self.weapon = weapon
        self.ocr_result = ocr_result
        self.builds = builds
        self.current_index = current_index
        self.image_url = image_url
        self.dev = dev
        self.fire_modes = list(fire_modes or [])
        self.fire_mode = fire_mode or (self.fire_modes[0] if self.fire_modes else None)
        if len(builds) >= 2:
            self.select = discord.ui.Select(
                options=self._options(),
                placeholder=f"Build: {_build_title(builds[current_index], weapon)}"[:150],
            )
            self.select.callback = self.on_select
            self.add_item(self.select)
        if len(self.fire_modes) >= 2:
            self.fire_select = discord.ui.Select(
                options=self._fire_options(),
                placeholder=f"Fire Mode: {self.fire_mode}"[:150],
            )
            self.fire_select.callback = self.on_fire_select
            self.add_item(self.fire_select)
        if extra_button is not None:
            self.add_item(extra_button)

    def _options(self) -> list:
        return [
            discord.SelectOption(
                label=_build_title(b, self.weapon)[:100],
                value=str(i),
                default=(i == self.current_index),
            )
            for i, b in enumerate(self.builds)
        ]

    def _fire_options(self) -> list:
        return [
            discord.SelectOption(
                label=mode[:100],
                value=mode,
                default=(mode == self.fire_mode),
            )
            for mode in self.fire_modes
        ]

    async def on_select(self, interaction: discord.Interaction):
        index = int(self.select.values[0])
        await interaction.response.defer()
        sim = await asyncio.get_event_loop().run_in_executor(
            _sim_executor, _appraise_sim, self.weapon, self.ocr_result, self.builds[index],
            self.fire_mode,
        )
        self.current_index = index
        self.select.placeholder = f"Build: {_build_title(self.builds[index], self.weapon)}"[:150]
        self.select.options = self._options()
        embed = _build_appraise_embed(self.ocr_result, sim, image_url=self.image_url,
                                      show_warnings=self.dev)
        await interaction.edit_original_response(embed=embed, view=self)

    async def on_fire_select(self, interaction: discord.Interaction):
        self.fire_mode = self.fire_select.values[0]
        await interaction.response.defer()
        sim = await asyncio.get_event_loop().run_in_executor(
            _sim_executor, _appraise_sim, self.weapon, self.ocr_result,
            self.builds[self.current_index], self.fire_mode,
        )
        self.fire_select.placeholder = f"Fire Mode: {self.fire_mode}"[:150]
        self.fire_select.options = self._fire_options()
        embed = _build_appraise_embed(self.ocr_result, sim, image_url=self.image_url,
                                      show_warnings=self.dev)
        await interaction.edit_original_response(embed=embed, view=self)

    async def on_timeout(self):
        self.select.disabled = True
        if getattr(self, "message", None) is not None:
            await self.message.edit(view=self)


def _best_slot_value(baseline: dict, best: dict | None) -> str:
    """One 'best slot' field value: the verdict or 'not slottable'."""
    if not baseline or best is None:
        return "Your riven is not slottable."
    value = (
        f"Slot {best['index'] + 1} ({best['replaced']}) — +{best['deltaPct']:.1f}% DPS\n"
        f"{baseline['dps']:,.0f} → {best['dps']:,.0f} DPS"
    )
    if baseline.get("modeName"):
        value += f" ({baseline['modeName']})"
    return value


def _build_appraise_embed(ocr_result: dict, sim: dict | None, image_url: str = None,
                          show_warnings: bool = True) -> discord.Embed:
    """Build the /appraise embed: riven image, build title, grades, best slot."""
    if "error" in ocr_result:
        return discord.Embed(
            title="OCR Failed",
            description="Could not read any text from the image. Please try a clearer screenshot.",
            color=0xFF4444,
        )

    weapon = ocr_result.get("weapon")
    if not weapon:
        return discord.Embed(
            title="Weapon Not Detected",
            description="Could not identify the weapon. Try a clearer screenshot.",
            color=0xFF4444,
        )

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

    rank = min(int(ocr_result.get("mod_rank") or 8), 8)

    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")

    display_weapon = best_variant or weapon.replace("_", " ").title()
    sim_ok = bool(sim and sim.get("ok"))

    if sim_ok:
        title = sim["build_title"]
        if sim.get("build_url"):
            title = f"[{title}]({sim['build_url']})"
        description = f"{display_weapon} • MR {ocr_result.get('mr') or '?'} • Rank {rank} • {ocr_result.get('rolls') or 0} rolls"
        if sim.get("build_source") == "family":
            description += f" • family build: {sim.get('build_weapon') or sim['build_title']}"
    else:
        title = display_weapon
        description = f"MR {ocr_result.get('mr') or '?'} • Rank {rank} • {ocr_result.get('rolls') or 0} rolls"

    embed = discord.Embed(title=title, description=description, color=0x3498DB)

    if image_url:
        embed.set_thumbnail(url=image_url)

    stat_lines = _build_stat_lines(pos_entries, neg_entry, grade_lookup)
    if stat_lines:
        embed.add_field(
            name="Grades",
            value="\n".join(stat_lines),
            inline=False,
        )

    if sim_ok:
        for scenario in sim["scenarios"]:
            label = (
                f" — {scenario.get('label') or scenario.get('faction')}"
                if len(sim["scenarios"]) > 1 else ""
            )
            embed.add_field(
                name=f"Best slot (conditionals){label}",
                value=_best_slot_value(scenario.get("baseline"), scenario.get("best")),
                inline=False,
            )
            no_cond = scenario.get("noConditionals")
            if no_cond:
                embed.add_field(
                    name=f"Best slot (no conditionals){label}",
                    value=_best_slot_value(no_cond.get("baseline"), no_cond.get("best")),
                    inline=False,
                )
    elif sim is not None:
        if sim.get("reason") == "no_build":
            note = sim.get("detail") or "No default build is available."
        elif sim.get("reason") == "no_stats":
            note = "The riven's stats could not be read, so no simulation was run."
        else:
            note = f"Simulation failed: {sim.get('detail') or 'unknown error'}"
        embed.add_field(name="Appraisal", value=note, inline=False)

    warnings = []
    if show_warnings:  # non-dev mode hides all warnings (user decision 2026-10-01)
        warnings = list(sim.get("warnings") or []) if sim else []
        if ocr_result.get("needs_review"):
            warnings.append("OCR confidence is low — double-check the detected stats.")
    if warnings:
        shown = warnings[:3]
        if len(warnings) > 3:
            shown.append(f"+{len(warnings) - 3} more warnings")
        embed.add_field(name="Warnings", value="\n".join(f"• {w}" for w in shown), inline=False)

    if sim_ok and sim["scenarios"]:
        cv = sim["scenarios"][0]["baseline"].get("cvPct")
        footer = "underframe.site simulation • 20 samples"
        if cv is not None:
            footer += f" • ±{cv:.1f}% noise"
        embed.set_footer(text=footer)

    return embed


# ── Trash gate ────────────────────────────────────────────────────────────────

def _build_trash_embed(ocr_result: dict, weapon: str | None, reasons: list,
                       price: int | None, image_url: str = None) -> discord.Embed:
    """The trash note: riven is worth base value, no grades, no sim."""
    display = weapon.replace("_", " ").title() if weapon else "Riven"
    rank = min(int(ocr_result.get("mod_rank") or 8), 8)
    embed = discord.Embed(
        title=f"{display} — worth base value",
        description=(
            "This riven is worth **base value**, some or all of its stats carry no value.\n"
            f"MR {ocr_result.get('mr') or '?'} • Rank {rank} • {ocr_result.get('rolls') or 0} rolls | Still in Beta testing consult riven guides"
        ),
        color=0xFF4444,
    )
    if image_url:
        embed.set_thumbnail(url=image_url)
    if price is not None:
        listing = f"**~{price}p** — lowest warframe.market riven auction from an ingame/online seller"
    else:
        listing = "No live price — check warframe.market for the current base value."
    embed.add_field(name="Cheapest online listing", value=listing, inline=False)
    embed.add_field(name="Why it's trash", value="\n".join(f"• {r}" for r in reasons), inline=False)
    embed.set_footer(text="warframe.market live price • no grades or DPS run")
    return embed


class BackToTrashButton(discord.ui.Button):
    """On the revealed appraisal — return to the trash verdict."""

    def __init__(self, weapon: str | None, ocr_result: dict, reasons: list,
                 price: int | None, image_url: str = None, dev: bool = False):
        super().__init__(label="Back to Trash Verdict", style=discord.ButtonStyle.secondary)
        self.weapon = weapon
        self.ocr_result = ocr_result
        self.reasons = reasons
        self.price = price
        self.image_url = image_url
        self.dev = dev

    async def callback(self, interaction: discord.Interaction):
        await interaction.response.defer()
        embed = _build_trash_embed(self.ocr_result, self.weapon, self.reasons,
                                   self.price, image_url=self.image_url)
        view = TrashNoteView(self.weapon, self.ocr_result, self.reasons,
                             self.price, image_url=self.image_url, dev=self.dev)
        await interaction.edit_original_response(embed=embed, view=view)


class TrashNoteView(discord.ui.View):
    """Trash note view — one button that runs the full appraisal anyway."""

    def __init__(self, weapon: str | None, ocr_result: dict, reasons: list,
                 price: int | None, image_url: str = None, dev: bool = False):
        super().__init__(timeout=300)
        self.weapon = weapon
        self.ocr_result = ocr_result
        self.reasons = reasons
        self.price = price
        self.image_url = image_url
        self.dev = dev
        button = discord.ui.Button(
            label="Show Appraisal Anyway",
            style=discord.ButtonStyle.primary,
        )
        button.callback = self.on_reveal
        self.add_item(button)

    async def on_reveal(self, interaction: discord.Interaction):
        await interaction.response.defer()
        builds, sim = [], None
        if self.weapon:
            builds, sim = await asyncio.get_event_loop().run_in_executor(
                _sim_executor, _appraise_setup, self.weapon, self.ocr_result,
            )
        embed = _build_appraise_embed(self.ocr_result, sim, image_url=self.image_url,
                                      show_warnings=self.dev)
        back = BackToTrashButton(self.weapon, self.ocr_result, self.reasons,
                                 self.price, image_url=self.image_url, dev=self.dev)
        fire_modes = (sim or {}).get("fire_modes") or []
        fire_mode = (sim or {}).get("fire_mode")
        if len(builds) >= 2 or len(fire_modes) >= 2:
            view = BuildSelectView(self.weapon, self.ocr_result, builds, 0,
                                   self.image_url, extra_button=back, dev=self.dev,
                                   fire_modes=fire_modes, fire_mode=fire_mode)
        else:
            view = discord.ui.View(timeout=300)
            view.add_item(back)
        await interaction.edit_original_response(embed=embed, view=view)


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

    # ── Slash command: /appraise ────────────────────────────────────────────

    @tree.command(name="appraise", description="Grade a riven and find its best mod slot (DPS sim)")
    @app_commands.describe(
        image="Paste a riven screenshot",
        url="Or provide an image URL instead of pasting",
        invisible="Only you can see the result (default: Yes)",
        dev="Developer password (shows stat weights and sim warnings)",
    )
    async def appraise_riven(
        interaction: discord.Interaction,
        image: discord.Attachment = None,
        url: str = None,
        invisible: bool = True,
        dev: str = None,
    ):
        if not _is_allowed(interaction):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return

        # Dev mode: optional password field. Wrong password -> nothing else.
        if dev is not None and dev != os.getenv("DEVPASS"):
            await interaction.response.send_message("Permission denied.", ephemeral=True)
            return

        await interaction.response.defer(ephemeral=invisible, thinking=True)

        # Get image bytes from attachment or URL
        if image and image.content_type and image.content_type.startswith("image/"):
            try:
                image_bytes = await image.read()
            except Exception as e:
                await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=True)
                return
            image_url = image.url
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
            image_url = url
        else:
            await interaction.followup.send(
                "Please either paste an image or provide an image URL.", ephemeral=True,
            )
            return

        # OCR first — grades go out immediately, the sim lands afterwards
        try:
            ocr_result = await asyncio.get_event_loop().run_in_executor(
                _executor, process_riven_image, image_bytes,
            )
        except Exception as e:
            await interaction.followup.send(f"Processing failed: {e}", ephemeral=True)
            return

        weapon = ocr_result.get("weapon") if "error" not in ocr_result else None

        # Trash gate — worthless rolls skip grades and the sim entirely
        is_trash, trash_reasons = detect_trash(ocr_result, weapon, show_weights=dev is not None)
        if is_trash:
            price = None
            if weapon:
                price = await asyncio.get_event_loop().run_in_executor(
                    _executor, fetch_cheapest_online, weapon,
                )
            embed = _build_trash_embed(ocr_result, weapon, trash_reasons, price, image_url=image_url)
            await interaction.edit_original_response(
                embed=embed,
                view=TrashNoteView(weapon, ocr_result, trash_reasons, price,
                                   image_url=image_url, dev=dev is not None),
            )
            return

        grades_embed, _ = _build_grade_embed(ocr_result, image_url=image_url)
        await interaction.followup.send(embed=grades_embed)

        builds = []
        sim = None
        if weapon:
            builds, sim = await asyncio.get_event_loop().run_in_executor(
                _sim_executor, _appraise_setup, weapon, ocr_result,
            )

        embed = _build_appraise_embed(ocr_result, sim, image_url=image_url,
                                      show_warnings=dev is not None)
        fire_modes = (sim or {}).get("fire_modes") or []
        fire_mode = (sim or {}).get("fire_mode")
        if len(builds) >= 2 or len(fire_modes) >= 2:
            view = BuildSelectView(weapon, ocr_result, builds, 0, image_url,
                                   dev=dev is not None, fire_modes=fire_modes,
                                   fire_mode=fire_mode)
        else:
            view = None
        await interaction.edit_original_response(embed=embed, view=view)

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

    bot.run(token)


if __name__ == "__main__":
    main()
