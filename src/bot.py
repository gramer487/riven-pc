"""
Discord bot for the Riven Price Checker.

Context menu: Right-click image → Apps → Price Check Riven (OCR-based)
Slash command: /stats — show how many rivens have been submitted
Slash command: /appraise — grades + best mod slot via DPS simulation
Slash command: /bis — best-in-slot riven roll for a weapon (community data)
Slash command: /devbis — create/update best-in-slot data (BUILDERUID only)
"""

import os
import io
import json
import asyncio
import hashlib
import hmac
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import discord
from discord import app_commands
from dotenv import load_dotenv
import requests

# Sibling imports
from ocr import process_riven_image, init_ocr
from grading import GradeCalculator
import underframe
import underframe_sim
import buildocr
import build_import
from trash_detector import detect_trash, fetch_cheapest_online, _family_name
from wfm_auction import auction_id_from_link, fetch_auction_riven
from leftright import analyze_leftright_image, analyze_rollguide_image

_grader = GradeCalculator()

# Thread pool for running blocking OCR/model calls without stalling the event loop
_executor = ThreadPoolExecutor(max_workers=2)

# Separate pool for DPS simulations — don't queue them behind OCR work
_sim_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sim")

def _is_owner(interaction: discord.Interaction) -> bool:
    """Owner check — compares against OWNERUID from .env (fails closed). Used by /stats."""
    owner_id = os.getenv("OWNERUID")
    return bool(owner_id) and str(interaction.user.id) == owner_id.strip()


def _is_builder(interaction: discord.Interaction) -> bool:
    """Builder check for /devbis — BUILDERUID from .env, owner always allowed. Fails closed."""
    builder_id = os.getenv("BUILDERUID")
    return (
        bool(builder_id) and str(interaction.user.id) == builder_id.strip()
    ) or _is_owner(interaction)


DATA_DIR = Path(__file__).parent.parent / "data"

STATS_FILE = DATA_DIR / "stats.json"
STATS_SALT_FILE = DATA_DIR / "stats_salt.txt"


def _stats_salt() -> bytes:
    """Load the /stats hashing salt, generating it on first run."""
    try:
        return STATS_SALT_FILE.read_bytes()
    except OSError:
        salt = secrets.token_bytes(32)
        STATS_SALT_FILE.write_bytes(salt)
        return salt


def _load_stats() -> tuple[set[str], int, int, int]:
    """Persisted stats: (salted user hashes, rivens appraised, leftright,
    rollguide)."""
    try:
        with open(STATS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return (
            set(data.get("user_hashes", [])),
            int(data.get("rivens_appraised", 0)),
            int(data.get("leftright", 0)),
            int(data.get("rollguide", 0)),
        )
    except (OSError, ValueError, TypeError):
        return set(), 0, 0, 0


def _save_stats(users: set[str], appraised: int, leftright: int,
                rollguide: int) -> None:
    """Write stats atomically; a failed write must never break an appraisal."""
    tmp = STATS_FILE.with_name(STATS_FILE.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "rivens_appraised": appraised,
                    "leftright": leftright,
                    "rollguide": rollguide,
                    "user_hashes": sorted(users),
                },
                f,
            )
        os.replace(tmp, STATS_FILE)
    except OSError as e:
        print(f"  stats write warning: {e}")

# /bis and /devbis are registered only in this guild for now (bis.json is
# still mostly empty — flip /bis global again once it's filled). /devbis's
# admin-only visibility is patched in after sync (discord.py has no
# default_member_permissions on tree.command). The BUILDERUID/OWNERUID
# check still gates actual use.
BIS_GUILD_ID = 1531066467640934671

_bis_cache = None
_bis_weapon_names_cache = None
_bis_families_cache = None


def _load_bis() -> dict:
    """data/bis.json {weapon display: {best_in_slot, negative, replacement, note}}, cached."""
    global _bis_cache
    if _bis_cache is None:
        try:
            with open(DATA_DIR / "bis.json", encoding="utf-8") as f:
                _bis_cache = json.load(f)
        except (OSError, ValueError):
            _bis_cache = {}
    return _bis_cache


def _has_bis_data(entry) -> bool:
    """True when any BiS field is filled — blank rows are only placeholders."""
    return isinstance(entry, dict) and any(
        entry.get(field) for field in ("best_in_slot", "negative", "replacement", "note")
    )


def _bis_entry(weapon: str) -> dict | None:
    """bis.json entry for the weapon — exact display name, then by family
    (a "Sobek" entry covers "Kuva Sobek", same logic as trash_exceptions).
    Blank placeholder rows count as no entry."""
    bis = _load_bis()
    exact = bis.get(weapon)
    if _has_bis_data(exact):
        return exact
    global _bis_families_cache
    if _bis_families_cache is None:
        _bis_families_cache = {
            _family_name(k): v for k, v in bis.items() if _has_bis_data(v)
        }
    return _bis_families_cache.get(_family_name(weapon))


def _devbis_write(weapon, action, first, negative, replacement, note, second) -> str:
    """Write a /devbis entry into data/bis.json; returns a status message.

    'update' requires a filled entry, 'create' requires a blank or missing
    one — the mismatch guards typos. Entries are written under the exact
    name typed (no family fallback — a variant row must be created
    explicitly). A second combination stores best_in_slot as a two-line list.
    """
    try:
        with open(DATA_DIR / "bis.json", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}

    exists = _has_bis_data(data.get(weapon))
    if action == "update" and not exists:
        return f"No entry for {weapon} — use create."
    if action == "create" and exists:
        return f"{weapon} already exists — use update."

    data[weapon] = {
        "best_in_slot": [first, second] if second else first,
        "negative": negative,
        "replacement": replacement,
        "note": note or "",
    }

    try:
        with open(DATA_DIR / "bis.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError as e:
        return f"Failed to write bis.json: {e}"

    # refresh the /bis caches so the new entry shows immediately
    global _bis_cache, _bis_families_cache
    _bis_cache = None
    _bis_families_cache = None
    return f"{'Updated' if action == 'update' else 'Created'} {weapon} ✓"


def _load_bis_weapon_names() -> list:
    """Weapon display names from weapons.json, sorted (autocomplete source)."""
    global _bis_weapon_names_cache
    if _bis_weapon_names_cache is None:
        try:
            with open(DATA_DIR / "weapons.json", encoding="utf-8") as f:
                data = json.load(f)
            _bis_weapon_names_cache = sorted(
                str(info["display"])
                for info in data.values()
                if isinstance(info, dict) and info.get("display")
            )
        except (OSError, ValueError, AttributeError):
            _bis_weapon_names_cache = []
    return _bis_weapon_names_cache


def _bis_choices(names: list, current: str) -> list:
    """Autocomplete choices matching `current`, prefix matches first."""
    cur = current.strip().lower()
    if not cur:
        return []
    matches = [n for n in names if cur in n.lower()]
    matches.sort(key=lambda n: (not n.lower().startswith(cur), n.lower()))
    return [app_commands.Choice(name=n, value=n) for n in matches[:25]]


# ── OCR Context Menu ── ──────────────────────────────────────────────────

# Common stat display names users will recognize.
# Maps API name → human-readable label (used by the grade embed).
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

    embed.set_footer(text="Use /appraise for grades, prices, and DPS sim")
    return embed


def _ocr_mod_rank(ocr_result: dict) -> int:
    """Mod rank 0-8; 8 when unknown (rank 0 is a valid unranked riven)."""
    rank = ocr_result.get("mod_rank")
    return 8 if rank is None else min(int(rank), 8)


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

    rank = ocr_result.get("mod_rank")
    if rank is None:
        rank = ocr_result.get("mr") or ocr_result.get("rank_from_dots") or 8
    rank = min(int(rank), 8)

    # Grade letters + best variant detection
    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")

    display_weapon = best_variant or weapon.replace("_", " ").title()
    embed = discord.Embed(title=display_weapon, color=0x5C0ABF)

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


def _read_custom_build(weapon: str, image_bytes: bytes, ocr_result: dict) -> dict:
    """Blocking: OCR a build screenshot and assemble a site-format build.

    Raises ValueError with a user-facing message when nothing usable was read.
    """
    build_ocr = buildocr.read_build(io.BytesIO(image_bytes))
    if build_ocr.get("riven"):
        raise ValueError(
            "The build screenshot shows a riven card — use a rivenless build "
            "so the sweep can test the riven in every slot."
        )
    if not build_ocr.get("mods"):
        raise ValueError("No mods could be read from the build screenshot.")
    build = build_import.build_from_ocr(weapon, build_ocr)
    if build is None:
        raise ValueError(f"The sim does not support {weapon}.")
    return build


def _build_title(build: dict, weapon: str) -> str:
    """The dropdown/title name for a build."""
    return build.get("name") or f"{weapon} — generated build"


class BuildImportModal(discord.ui.Modal, title="Import custom build"):
    """Upload a build screenshot; the riven is swept into that build."""

    upload = discord.ui.Label(
        text="Build screenshot",
        description="Include a full build screenshot with all the mods and arcanes visible.",
        component=discord.ui.FileUpload(required=True),
    )

    def __init__(self, view: "BuildSelectView"):
        super().__init__(timeout=300)
        self.view_ref = view
        self.origin = None

    async def on_submit(self, interaction: discord.Interaction):
        attachment = self.upload.component.values[0]
        # OCR + sim take far longer than the 3 s modal-submit window.
        await interaction.response.defer(thinking=True, ephemeral=True)
        view = self.view_ref
        try:
            image_bytes = await attachment.read()
            build = await asyncio.get_event_loop().run_in_executor(
                _executor, _read_custom_build, view.weapon, image_bytes, view.ocr_result,
            )
            sim = await asyncio.get_event_loop().run_in_executor(
                _sim_executor, _appraise_sim, view.weapon, view.ocr_result, build,
                view.fire_mode,
            )
        except Exception as e:
            await interaction.edit_original_response(content=f"Import failed: {e}")
            return
        view.current_build = build
        view.build_image_url = attachment.url
        view.current_sim = sim
        view.fire_mode = sim.get("fire_mode") or view.fire_mode
        # The imported build may be the first sim with conditionals — add the
        # toggle the view was built without.
        if not view.has_no_cond_button and any(
            s.get("noConditionals") for s in (sim or {}).get("scenarios") or []
        ):
            view.add_item(NoConditionalsButton(view))
            view.has_no_cond_button = True
        embed = _build_appraise_embed(view.ocr_result, sim, image_url=view.image_url,
                                      show_warnings=view.dev,
                                      build_image_url=view.build_image_url,
                                      show_no_conditionals=view.show_no_conditionals)
        await self.origin.edit_original_response(embed=embed, view=view)
        await interaction.edit_original_response(content="Build imported.")


class ImportBuildButton(discord.ui.Button):
    """Opens the upload modal; edits the appraisal message when it returns."""

    def __init__(self):
        super().__init__(label="Import custom build", style=discord.ButtonStyle.secondary)

    async def callback(self, interaction: discord.Interaction):
        modal = BuildImportModal(self.view)
        modal.origin = interaction
        await interaction.response.send_modal(modal)


class NoConditionalsButton(discord.ui.Button):
    """Swaps the embed between the conditionals and no-conditionals verdicts."""

    def __init__(self, view: "BuildSelectView"):
        super().__init__(label="Show non conditional verdict",
                         style=discord.ButtonStyle.secondary)
        self.view_ref = view

    async def callback(self, interaction: discord.Interaction):
        view = self.view_ref
        view.show_no_conditionals = not view.show_no_conditionals
        self.label = ("Show conditional verdict" if view.show_no_conditionals
                      else "Show non conditional verdict")
        embed = _build_appraise_embed(
            view.ocr_result, view.current_sim, image_url=view.image_url,
            show_warnings=view.dev, build_image_url=view.build_image_url,
            show_no_conditionals=view.show_no_conditionals,
        )
        await interaction.response.edit_message(embed=embed, view=view)


class BuildSelectView(discord.ui.View):
    """Dropdown of the weapon's builds on the /appraise embed.

    Selecting a build re-runs the slot sweep for it and edits the
    message with the new verdicts.
    """

    def __init__(self, weapon: str, ocr_result: dict, builds: list,
                 current_index: int, image_url: str = None,
                 extra_button: discord.ui.Button = None, dev: bool = False,
                 fire_modes: list = None, fire_mode: str = None,
                 current_build: dict = None, build_image_url: str = None,
                 current_sim: dict = None):
        super().__init__(timeout=300)
        self.weapon = weapon
        self.ocr_result = ocr_result
        self.builds = builds
        self.current_index = current_index
        # An imported build has no dropdown entry, so it is passed in directly.
        self.current_build = builds[current_index] if builds else current_build
        self.build_image_url = build_image_url
        self.image_url = image_url
        self.dev = dev
        self.current_sim = current_sim
        self.show_no_conditionals = False
        self.has_no_cond_button = False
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
        if self.weapon:
            self.add_item(ImportBuildButton())
        if any(s.get("noConditionals") for s in (current_sim or {}).get("scenarios") or []):
            self.add_item(NoConditionalsButton(self))
            self.has_no_cond_button = True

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
        self.current_build = self.builds[index]
        self.build_image_url = None  # a listed build has no screenshot of its own
        self.current_sim = sim
        self.select.placeholder = f"Build: {_build_title(self.builds[index], self.weapon)}"[:150]
        self.select.options = self._options()
        embed = _build_appraise_embed(self.ocr_result, sim, image_url=self.image_url,
                                      show_warnings=self.dev,
                                      build_image_url=self.build_image_url,
                                      show_no_conditionals=self.show_no_conditionals)
        await interaction.edit_original_response(embed=embed, view=self)

    async def on_fire_select(self, interaction: discord.Interaction):
        self.fire_mode = self.fire_select.values[0]
        await interaction.response.defer()
        sim = await asyncio.get_event_loop().run_in_executor(
            _sim_executor, _appraise_sim, self.weapon, self.ocr_result,
            self.current_build, self.fire_mode,
        )
        self.fire_select.placeholder = f"Fire Mode: {self.fire_mode}"[:150]
        self.fire_select.options = self._fire_options()
        self.current_sim = sim
        embed = _build_appraise_embed(self.ocr_result, sim, image_url=self.image_url,
                                      show_warnings=self.dev,
                                      build_image_url=self.build_image_url,
                                      show_no_conditionals=self.show_no_conditionals)
        await interaction.edit_original_response(embed=embed, view=self)

    async def on_timeout(self):
        # self.select only exists when there are ≥2 builds — a single-build
        # weapon or an imported build has no dropdown.
        if getattr(self, "select", None) is not None:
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
                          show_warnings: bool = True,
                          build_image_url: str = None,
                          show_no_conditionals: bool = False) -> discord.Embed:
    """Build the /appraise embed: riven image, build title, grades, best slot.

    `image_url` is the riven screenshot (thumbnail); `build_image_url` is the
    imported build screenshot, shown as the embed's large image.
    `show_no_conditionals` picks which of the two verdict passes to show.
    """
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

    rank = _ocr_mod_rank(ocr_result)

    grade_info = _compute_grade_letters(weapon, pos_entries, neg_entry, rank)
    grade_lookup = grade_info["grades"]
    best_variant = grade_info.get("best_variant")

    display_weapon = best_variant or weapon.replace("_", " ").title()
    sim_ok = bool(sim and sim.get("ok"))

    title_url = None
    if sim_ok:
        title = sim["build_title"]
        title_url = sim.get("build_url")
        description = f"{display_weapon} • MR {ocr_result.get('mr') or '?'} • Rank {rank} • {ocr_result.get('rolls') or 0} rolls"
        if sim.get("build_source") == "family":
            description += f" • family build: {sim.get('build_weapon') or sim['build_title']}"
    else:
        title = display_weapon
        description = f"MR {ocr_result.get('mr') or '?'} • Rank {rank} • {ocr_result.get('rolls') or 0} rolls"

    embed = discord.Embed(title=title, url=title_url, description=description, color=0x5C0ABF)

    if image_url:
        embed.set_thumbnail(url=image_url)
    if build_image_url:
        embed.set_image(url=build_image_url)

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
            # One verdict field per scenario: conditionals by default, the
            # no-conditionals pass when the view's button is toggled on.
            no_cond = scenario.get("noConditionals") if show_no_conditionals else None
            if no_cond:
                embed.add_field(
                    name=f"Best slot (no conditionals){label}",
                    value=_best_slot_value(no_cond.get("baseline"), no_cond.get("best")),
                    inline=False,
                )
            else:
                embed.add_field(
                    name=f"Best slot (conditionals){label}",
                    value=_best_slot_value(scenario.get("baseline"), scenario.get("best")),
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
        # 5s matches the runner's hardcoded maxTime in sim_runner.js
        footer = "underframe.site simulation • 20 samples • 5s sim time"
        if cv is not None:
            footer += f" • ±{cv:.1f}% noise"
        embed.set_footer(text=footer)

    return embed


# ── Trash gate ────────────────────────────────────────────────────────────────

def _build_trash_embed(ocr_result: dict, weapon: str | None, reasons: list,
                       price: int | None, image_url: str = None) -> discord.Embed:
    """The trash note: riven is worth base value, no grades, no sim."""
    display = weapon.replace("_", " ").title() if weapon else "Riven"
    rank = _ocr_mod_rank(ocr_result)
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
        view = BuildSelectView(self.weapon, self.ocr_result, builds, 0,
                               self.image_url, extra_button=back, dev=self.dev,
                               fire_modes=fire_modes, fire_mode=fire_mode,
                               current_sim=sim)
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
    bot = discord.Client(intents=intents)
    tree = app_commands.CommandTree(bot)

    # Usage stats — persisted in data/stats.json; user IDs only as salted
    # HMACs, so counts survive restarts without storing raw IDs.
    stats_users, stats_appraised, stats_leftright, stats_rollguide = _load_stats()
    stats_salt = _stats_salt()

    # Pre-download OCR model in background
    print("Pre-loading OCR model...")
    try:
        init_ocr()
    except Exception as e:
        print(f"  OCR init warning: {e}")

    async def _restrict_devbis():
        """PATCH /devbis to admin-visible in its guild after sync.

        discord.py 2.7's tree.command has no default_member_permissions, so
        set it via the API instead. Non-fatal: the BUILDERUID gate still
        guards actual use even if this fails.
        """
        guild = discord.Object(id=BIS_GUILD_ID)
        for cmd in await tree.fetch_commands(guild=guild):
            if cmd.name == "devbis":
                app = await bot.application_info()
                resp = requests.patch(
                    f"https://discord.com/api/v10/applications/{app.id}"
                    f"/guilds/{BIS_GUILD_ID}/commands/{cmd.id}",
                    headers={"Authorization": f"Bot {token}"},
                    json={"default_member_permissions": "8"},  # ADMINISTRATOR bit
                    timeout=10,
                )
                if resp.status_code != 200:
                    print(f"  devbis permission patch HTTP {resp.status_code}: {resp.text[:200]}")
                return

    @bot.event
    async def on_ready():
        # tree.sync() alone only syncs GLOBAL commands in discord.py — the
        # guild-scoped /bis and /devbis need an explicit per-guild sync.
        await tree.sync()
        try:
            await tree.sync(guild=discord.Object(id=BIS_GUILD_ID))
        except Exception as e:
            print(f"  guild sync warning (is the bot still in the bis guild?): {e}")
        try:
            await _restrict_devbis()
        except Exception as e:
            print(f"  devbis permission patch warning: {e}")
        print(f"Logged in as {bot.user}. Slash commands and context menus synced.")

    # ── Slash command: /stats ──────────────────────────────────────────────

    @tree.command(name="stats", description="Unique users and rivens appraised (owner only)")
    @app_commands.describe(invisible="Only you can see the result (default: Yes)")
    async def stats_command(interaction: discord.Interaction, invisible: bool = True):
        if not _is_owner(interaction):
            await interaction.response.send_message(
                "You are not authorized to use this command.", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=invisible)

        embed = discord.Embed(
            title="Riven Appraisal Stats",
            color=0xFF3366,
        )

        embed.add_field(name="Unique Users", value=str(len(stats_users)), inline=True)
        embed.add_field(name="Rivens Appraised", value=str(stats_appraised), inline=True)
        embed.add_field(name="Rivens Left/Right", value=str(stats_leftright), inline=True)
        embed.add_field(name="Rivens Roll Guide", value=str(stats_rollguide), inline=True)

        await interaction.followup.send(embed=embed, ephemeral=invisible)

    # ── Slash command: /bis ────────────────────────────────────────────────

    @tree.command(
        name="bis",
        description="Best-in-slot riven roll for a weapon (community data)",
        guild=discord.Object(id=BIS_GUILD_ID),
    )
    @app_commands.describe(
        weapon="Weapon name (autocompletes from the weapon list)",
        invisible="Only you can see the result (default: Yes)",
    )
    async def bis_command(interaction: discord.Interaction, weapon: str, invisible: bool = True):
        await interaction.response.defer(ephemeral=invisible)

        embed = discord.Embed(title=weapon, color=discord.Color.gold())
        entry = _bis_entry(weapon)
        if not entry:
            embed.description = "No BiS data for this weapon yet."
            await interaction.followup.send(embed=embed, ephemeral=invisible)
            return

        best = entry.get("best_in_slot")
        if isinstance(best, list):
            best = "\n".join(best)  # some weapons have multiple best combos
        embed.add_field(name="Best Combination", value=best or "—", inline=False)
        embed.add_field(name="Negative", value=entry.get("negative") or "—", inline=True)
        embed.add_field(name="Replacement", value=entry.get("replacement") or "—", inline=True)
        if entry.get("note"):
            embed.add_field(name="Note", value=entry["note"], inline=False)
        # Footers don't render markdown links, so the attribution sits in the
        # last field: same text, clickable to the profile, no mention ping.
        embed.add_field(
            name="​",
            value="data gathered from <@!631020173972865034> / bestinslots",
            inline=False,
        )
        await interaction.followup.send(embed=embed, ephemeral=invisible)

    @bis_command.autocomplete("weapon")
    async def bis_weapon_autocomplete(interaction: discord.Interaction, current: str):
        # Only weapons that actually have BiS data are offered.
        names = [k for k, v in _load_bis().items() if _has_bis_data(v)]
        return _bis_choices(names, current)

    # ── Slash command: /devbis ─────────────────────────────────────────────

    @tree.command(
        name="devbis",
        description="Create/update best-in-slot data (builder only)",
        guild=discord.Object(id=BIS_GUILD_ID),
    )
    @app_commands.describe(
        action="Create a new entry or update an existing one",
        weapon="Weapon name (autocompletes with the weapons that need/use an entry)",
        first="Best combination (e.g. MS FR SDMG)",
        negative="Best negative (e.g. ZOOM)",
        replacement="Replacement mod(s) (e.g. Shotgun Barrage)",
        note="Optional note",
        second="Optional second best combination",
    )
    @app_commands.choices(
        action=[
            app_commands.Choice(name="update", value="update"),
            app_commands.Choice(name="create", value="create"),
        ]
    )
    async def devbis_command(
        interaction: discord.Interaction,
        action: str,
        weapon: str,
        first: str,
        negative: str,
        replacement: str,
        note: str = None,
        second: str = None,
    ):
        if not _is_builder(interaction):
            await interaction.response.send_message(
                "You are not authorized to use this command.", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=True)
        status = _devbis_write(weapon, action, first, negative, replacement, note, second)
        await interaction.followup.send(status, ephemeral=True)

    @devbis_command.autocomplete("weapon")
    async def devbis_weapon_autocomplete(interaction: discord.Interaction, current: str):
        # action is the first option, so it is already filled in when the
        # weapon field autocompletes: create offers weapons without an
        # entry, update offers the ones that have one.
        action = interaction.namespace.action
        bis = _load_bis()
        if action == "create":
            names = [n for n in _load_bis_weapon_names()
                     if not _has_bis_data(bis.get(n))]
        elif action == "update":
            names = [k for k, v in bis.items() if _has_bis_data(v)]
        else:  # action not picked yet — offer everything
            names = sorted(set(_load_bis_weapon_names())
                           | {k for k, v in bis.items() if _has_bis_data(v)})
        return _bis_choices(names, current)

    # ── Slash command: /appraise ────────────────────────────────────────────

    @tree.command(name="appraise", description="Grade a riven and find its best mod slot (DPS sim)")
    @app_commands.describe(
        image="Paste a riven screenshot",
        url="Or an image URL / warframe.market auction link instead of pasting",
        custombuild="Build screenshot — sweep the riven into it instead of featured builds",
        invisible="Only you can see the result (default: Yes)",
        dev="Developer password (shows stat weights and sim warnings)",
    )
    async def appraise_riven(
        interaction: discord.Interaction,
        image: discord.Attachment = None,
        url: str = None,
        custombuild: discord.Attachment = None,
        invisible: bool = True,
        dev: str = None,
    ):
        nonlocal stats_appraised

        # Dev mode: optional password field. Wrong password -> nothing else.
        if dev is not None and dev != os.getenv("DEVPASS"):
            await interaction.response.send_message("Permission denied.", ephemeral=True)
            return

        await interaction.response.defer(ephemeral=invisible, thinking=True)

        ocr_result = None
        # Get image bytes from attachment or URL
        if image and image.content_type and image.content_type.startswith("image/"):
            try:
                image_bytes = await image.read()
            except Exception as e:
                await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=True)
                return
            image_url = image.url
        elif url:
            auction_id = auction_id_from_link(url)
            if auction_id:
                # warframe.market auction link: the auction API carries the
                # same data OCR reads off a screenshot — no image to OCR.
                try:
                    ocr_result = await asyncio.get_event_loop().run_in_executor(
                        _executor, fetch_auction_riven, auction_id,
                    )
                except ValueError as e:
                    await interaction.followup.send(str(e), ephemeral=True)
                    return
                image_url = None
            else:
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
                "Please paste an image, an image URL, or a warframe.market auction link.",
                ephemeral=True,
            )
            return

        # OCR first — grades go out immediately, the sim lands afterwards
        if ocr_result is None:
            try:
                ocr_result = await asyncio.get_event_loop().run_in_executor(
                    _executor, process_riven_image, image_bytes,
                )
            except Exception as e:
                await interaction.followup.send(f"Processing failed: {e}", ephemeral=True)
                return

        # Every OCR'd riven counts as appraised (user ID kept only as an HMAC)
        stats_users.add(
            hmac.new(stats_salt, str(interaction.user.id).encode(), hashlib.sha256).hexdigest()
        )
        stats_appraised += 1
        _save_stats(stats_users, stats_appraised, stats_leftright, stats_rollguide)

        weapon = ocr_result.get("weapon") if "error" not in ocr_result else None

        # A custom build replaces the featured builds entirely: read it first
        # so a failed read still produces an appraisal embed with the reason.
        custom_build = None
        custom_error = None
        if custombuild is not None:
            if not (custombuild.content_type or "").startswith("image/"):
                custom_error = "The custombuild attachment is not an image."
            elif weapon:
                try:
                    build_bytes = await custombuild.read()
                    custom_build = await asyncio.get_event_loop().run_in_executor(
                        _executor, _read_custom_build, weapon, build_bytes, ocr_result,
                    )
                except Exception as e:
                    custom_error = str(e)
            else:
                custom_error = "The weapon was not identified, so the build was not used."

        # Trash gate — worthless rolls skip grades and the sim entirely.
        # A custom build run is always a sim request, so it skips the gate.
        is_trash, trash_reasons = False, []
        if custombuild is None:
            is_trash, trash_reasons = detect_trash(ocr_result, weapon,
                                                   show_weights=dev is not None)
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
            if custombuild is not None:
                if custom_build is not None:
                    sim = await asyncio.get_event_loop().run_in_executor(
                        _sim_executor, _appraise_sim, weapon, ocr_result, custom_build,
                    )
                else:
                    # no_build renders the detail verbatim instead of
                    # "Simulation failed: ..." — it's a bad screenshot, not a sim error.
                    sim = {"ok": False, "reason": "no_build", "warnings": [],
                           "detail": custom_error}
            else:
                builds, sim = await asyncio.get_event_loop().run_in_executor(
                    _sim_executor, _appraise_setup, weapon, ocr_result,
                )

        build_image_url = custombuild.url if custom_build is not None else None
        embed = _build_appraise_embed(ocr_result, sim, image_url=image_url,
                                      show_warnings=dev is not None,
                                      build_image_url=build_image_url)
        fire_modes = (sim or {}).get("fire_modes") or []
        fire_mode = (sim or {}).get("fire_mode")
        view = BuildSelectView(weapon, ocr_result, builds, 0, image_url,
                               dev=dev is not None, fire_modes=fire_modes,
                               fire_mode=fire_mode, current_build=custom_build,
                               build_image_url=build_image_url, current_sim=sim)
        await interaction.edit_original_response(embed=embed, view=view)

    # ── Slash command: /leftright ───────────────────────────────────────────

    @tree.command(name="leftright", description="Pick the better card on a Kuva reroll screen")
    @app_commands.describe(
        image="Paste the left/right reroll screenshot",
        wanted="Wanted roll acronyms, e.g. `CC CD VIR -Z`, `MS VIR DMG -h` (-h = harmless neg)",
        invisible="Only you can see the result (default: Yes)",
        dev="Developer password (shows stat weights)",
    )
    async def leftright_command(
        interaction: discord.Interaction,
        image: discord.Attachment,
        wanted: str,
        invisible: bool = True,
        dev: str = None,
    ):
        nonlocal stats_leftright
        if dev is not None and dev != os.getenv("DEVPASS"):
            await interaction.response.send_message("Permission denied.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=invisible, thinking=True)

        if not (image.content_type or "").startswith("image/"):
            await interaction.followup.send("The attachment is not an image.", ephemeral=invisible)
            return
        try:
            image_bytes = await image.read()
        except Exception as e:
            await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=invisible)
            return
        try:
            res = await asyncio.get_event_loop().run_in_executor(
                _executor, analyze_leftright_image, image_bytes, wanted,
                dev is not None,
            )
        except Exception as e:
            await interaction.followup.send(f"Processing failed: {e}", ephemeral=invisible)
            return
        if "error" in res:
            await interaction.edit_original_response(content=res["error"])
            return
        stats_users.add(
            hmac.new(stats_salt, str(interaction.user.id).encode(), hashlib.sha256).hexdigest()
        )
        stats_leftright += 1
        _save_stats(stats_users, stats_appraised, stats_leftright, stats_rollguide)
        await interaction.edit_original_response(content=res["text"])

    # ── Slash command: /rollguide ───────────────────────────────────────────

    @tree.command(name="rollguide", description="Rolling steps from a single riven screenshot to a wanted roll")
    @app_commands.describe(
        image="Paste a single riven screenshot",
        wanted="Wanted roll acronyms, e.g. `CC CD VIR -Z`, `MS VIR -h` (-h = harmless neg)",
        invisible="Only you can see the result (default: Yes)",
    )
    async def rollguide_command(
        interaction: discord.Interaction,
        image: discord.Attachment,
        wanted: str,
        invisible: bool = True,
    ):
        nonlocal stats_rollguide
        await interaction.response.defer(ephemeral=invisible, thinking=True)

        if not (image.content_type or "").startswith("image/"):
            await interaction.followup.send("The attachment is not an image.", ephemeral=invisible)
            return
        try:
            image_bytes = await image.read()
        except Exception as e:
            await interaction.followup.send(f"Failed to read attachment: {e}", ephemeral=invisible)
            return
        try:
            res = await asyncio.get_event_loop().run_in_executor(
                _executor, analyze_rollguide_image, image_bytes, wanted,
            )
        except Exception as e:
            await interaction.followup.send(f"Processing failed: {e}", ephemeral=invisible)
            return
        if "error" in res:
            await interaction.edit_original_response(content=res["error"])
            return
        stats_users.add(
            hmac.new(stats_salt, str(interaction.user.id).encode(), hashlib.sha256).hexdigest()
        )
        stats_rollguide += 1
        _save_stats(stats_users, stats_appraised, stats_leftright, stats_rollguide)
        await interaction.edit_original_response(content=res["text"])

    # ── Context menu: Price Check Riven (right-click image) ─────────────────

    @tree.context_menu(name="Price Check Riven")
    async def price_check_riven(interaction: discord.Interaction, message: discord.Message):
        """Right-click on a message with a riven image → OCR readout."""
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

        # Build embed
        embed = _build_ocr_embed(ocr_result)

        await interaction.followup.send(
            embed=embed,
            ephemeral=True,
        )

    bot.run(token)


if __name__ == "__main__":
    main()
