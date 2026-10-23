'use strict';
// Headless runner: loads underframe.site's script.js behind a DOM shim,
// runs the site's own stat pipeline + WASM sim for a riven slot sweep.
// JSON request on stdin; one JSON response on stdout; exit 1 on error.

const fs = require('fs');
const vm = require('vm');

function fail(stage, error) {
    console.log(JSON.stringify({
        ok: false,
        stage,
        error: String((error && error.message) || error),
        stack: String((error && error.stack) || '')
    }));
    process.exit(1);
}

// ---------- DOM shim (must exist before script.js is evaluated) ----------
function makeClassListShim() {
    return { add() {}, remove() {}, toggle() {}, contains() { return false; } };
}
function makeStyleShim() {
    return new Proxy({}, {
        get() { return ''; },
        set() { return true; }
    });
}
let inertSelf = null;
function inertElement() {
    if (inertSelf) return inertSelf;
    inertSelf = new Proxy(function () {}, {
        get(target, prop) {
            if (prop === Symbol.toPrimitive) return () => '';
            if (prop === 'value') return '';
            if (prop === 'checked') return false;
            if (prop === 'disabled') return false;
            if (prop === 'options') return [];
            if (prop === 'length') return 0;
            if (prop === 'classList') return makeClassListShim();
            if (prop === 'style') return makeStyleShim();
            if (prop === 'dataset') return {};
            if (prop === 'textContent' || prop === 'innerHTML' || prop === 'text') return '';
            if (prop === 'toString') return () => '[object InertElement]';
            if (prop === 'valueOf') return () => 0;
            return inertSelf;
        },
        apply() { return inertSelf; },
        set() { return true; },
        has() { return true; },
        getOwnPropertyDescriptor() {
            return { configurable: true, enumerable: true, writable: true, value: undefined };
        }
    });
    return inertSelf;
}

function installShim() {
    const elementCache = new Map();
    const document = {
        readyState: 'complete',
        documentElement: inertElement(),
        body: inertElement(),
        head: inertElement(),
        getElementById(id) {
            let el = elementCache.get(id);
            if (!el) { el = inertElement(); elementCache.set(id, el); }
            return el;
        },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        createElement() { return inertElement(); },
        createElementNS() { return inertElement(); },
        createTextNode() { return inertElement(); },
        addEventListener() {},
        removeEventListener() {},
        dispatchEvent() { return true; },
        currentScript: null
    };
    globalThis.document = document;
    globalThis.window = globalThis;
    globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
    // Node 21+ ships a getter-only `navigator` global — must defineProperty, not assign
    Object.defineProperty(globalThis, 'navigator', {
        value: {
            userAgent: 'NodeHeadless', platform: 'Node', language: 'en-US',
            clipboard: { writeText() { return Promise.resolve(); } }
        },
        configurable: true, writable: true
    });
    globalThis.location = {
        href: 'https://www.underframe.site/', hostname: 'www.underframe.site',
        origin: 'https://www.underframe.site', pathname: '/', search: '', hash: '',
        protocol: 'https:', reload() {}
    };
    globalThis.matchMedia = () => ({
        matches: false, media: '',
        addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}
    });
    globalThis.requestAnimationFrame = () => 0;
    globalThis.cancelAnimationFrame = () => {};
    globalThis.fetch = () => Promise.reject(new Error('fetch is disabled in the headless sim runner'));
    globalThis.Worker = class {
        constructor() { throw new Error('Worker is disabled in the headless sim runner'); }
    };
    if (globalThis.URL && typeof globalThis.URL.createObjectURL === 'function') {
        const orig = globalThis.URL.createObjectURL;
        if (orig.length > 0) { /* node has it; leave as-is */ }
    }
    globalThis.HTMLElement = class HTMLElement {};
    globalThis.addEventListener = () => {};
    globalThis.removeEventListener = () => {};
    globalThis.getComputedStyle = () => ({ getPropertyValue() { return ''; } });
    globalThis.customElements = { define() {} };
    globalThis.requestIdleCallback = () => 0;
}

const BOOT_SRC = `
(() => {
    const data = __API_DATA__;
    AppState.weapons = Array.isArray(data.weapons) ? data.weapons : [];
    AppState.mods = data.mods || [];
    AppState.modMap = new Map(AppState.mods.map(m => [m['Local Name'], m]));
    AppState.riven_stats = data.riven_stats || {};
    AppState.weapon_dispositions = data.weapon_dispositions || {};
    AppState.conditionals = data.conditionals || { galvanized_mods: [], misc_mods: [], arcanes: [] };
    AppState.stances = sanitizeStanceData(data.stances || []);
    AppState.modeComboGainOverrides = Array.isArray(data.mode_combo_gain_overrides) ? data.mode_combo_gain_overrides : [];
    AppState.co_data = data.co_data || {};
    AppState.stance_co_data = data.stance_co_data || {};
    AppState.incarnons = Array.isArray(data.incarnons) ? data.incarnons : [];
    AppState.reload_data = data.reload_data || {};
    AppState.arcanes = data.arcanes || [];
    AppState.archon_shards = (data.archon_shards && data.archon_shards['Archon Shards']) || [];
    AppState.dummyPresets = data.dummy_presets || {};
    AppState.externalStatuses = [];
    AppState.activeConditionals = {};
    AppState.lastIncarnonConditionalStats = {};
    AppState.lastIncarnonInitialComboBonus = 0;
    // getEnemyConfig drives bane-mod + riven faction-stat gating; the headless
    // runner points it at the active scenario's enemy config instead of the DOM.
    getEnemyConfig = () => __ENEMY_HOLDER__.config || Object.assign({}, ENEMY_PRESET_DEFAULTS);
})();
`;

const COMPUTE_SRC = `
(() => {
    const req = __REQUEST__;
    const Module = __MODULE__;
    const t0 = Date.now();

    const SAMPLES = Math.max(1, Math.min(200, Number(req.samples) || 20));
    const seedBase = (Number(req.seedBase) >>> 0) || 1;

    let currentStage = 'cache';
    try {
        const build = JSON.parse(JSON.stringify(req.build));
        // Family fallback: the build may come from a variant weapon (e.g. Kuva
        // Sobek build for a Sobek riven). The sim runs on the riven's own weapon
        // with the build's mods — retarget itemName so the site's pipeline
        // (weapon lookup, fire modes, dispos) resolves the OCR'd weapon.
        if (req.weapon && req.weapon !== build.itemName) {
            if (!AppState.weapons.some(w => w && w.name === req.weapon)) {
                return JSON.stringify({ ok: false, stage: 'baseline', error: 'Weapon "' + req.weapon + '" not found in the weapon database.' });
            }
            build.itemName = req.weapon;
        }
        if (!Array.isArray(build.arcanes)) build.arcanes = [];
        if (!Array.isArray(build.customFireModes)) build.customFireModes = [];
        if (!Array.isArray(build.archon_shards)) build.archon_shards = [];
        if (!Array.isArray(build.externalStatuses)) build.externalStatuses = [];
        if (!Array.isArray(build.customPolarities)) build.customPolarities = [];
        if (!build.activeConditionals || typeof build.activeConditionals !== 'object') build.activeConditionals = {};

        const weaponData = getWeaponDataForBuild(build);
        if (!weaponData) {
            return JSON.stringify({ ok: false, stage: 'baseline', error: 'Weapon data not found for build.itemName: ' + build.itemName });
        }
        const rivenType = getRivenTypeForWeapon(weaponData);
        const riven = req.riven ? JSON.parse(JSON.stringify(req.riven)) : null;
        const warnings = [];

        // ---- scenarios: default Grineer dummy + one per faction the riven's
        // stats or the build's faction mods care about. A faction bonus is worth
        // nothing against other factions, so a Grineer-only source also gets a
        // Corpus run — the default Grineer dummy is the matching one. ----
        const FACTION_STAT_PREFIX = 'Damage vs.';
        const factionFromStatName = (name) => {
            if (typeof name !== 'string' || !name.startsWith(FACTION_STAT_PREFIX)) return null;
            return name.slice(FACTION_STAT_PREFIX.length).trim();
        };
        // Bane/Cleanse/Expel/Smite mods: the catalogue marks them with a
        // GAMEPLAY_FACTION_DAMAGE stat; the faction is in the description.
        const factionFromModName = (name) => {
            const mod = AppState.modMap.get(name);
            if (!mod || !Array.isArray(mod.Stats)) return null;
            if (!mod.Stats.some(s => s && s.UpgradeType === 'GAMEPLAY_FACTION_DAMAGE')) return null;
            const match = /Damage to (.+)$/i.exec(String(mod.Description || ''));
            return match ? match[1].trim() : null;
        };
        const findPresetForFaction = (normFaction) => {
            const entries = Array.isArray(AppState.dummyPresets) ? AppState.dummyPresets : Object.entries(AppState.dummyPresets || {});
            for (const entry of entries) {
                let name, preset;
                if (Array.isArray(entry)) { name = entry[0]; preset = entry[1]; } else { name = preset = entry; }
                if (!preset || typeof preset !== 'object') continue;
                const presetFaction = String(normalizeEnemyFaction(preset.faction) || '').toLowerCase();
                if (presetFaction === normFaction) {
                    return { name: String(name || preset.name || presetFaction), preset };
                }
            }
            return null;
        };

        // The site's getEnemyConfig() at default UI state always sends the full
        // shape below. A bare ENEMY_PRESET_DEFAULTS copy would sanitize to
        // attenuationStatusCap 0 — the wasm reads that as "zero statuses may be
        // applied", which disables all procs: no Condition Overload, no viral,
        // no DoTs (verified: 245k DPS vs 8.4k on the Dual Ichor trusted build).
        const defaultEnemyConfig = Object.assign({}, ENEMY_PRESET_DEFAULTS, {
            headshotMultiplier: 3,
            isHeadshot: false,
            headshotAccuracy: 1.0,
            headCritEnabled: false,
            headCritMultiplier: 2,
            damageResistanceMultiplier: 1,
            attenuationEnabled: false,
            attenuationMdpt: 0,
            attenuationMdps: 0,
            attenuationStatusCap: -1
        });
        const scenarios = [];
        scenarios.push({
            label: 'Default Grineer Dummy', faction: 'Grineer', presetName: null,
            enemyConfig: defaultEnemyConfig
        });
        {
            const factionNames = new Map(); // normalized -> display name, discovery order
            const addFaction = (faction) => {
                if (!faction) return;
                const norm = String(normalizeEnemyFaction(faction) || '').toLowerCase();
                if (norm && !factionNames.has(norm)) factionNames.set(norm, faction);
            };
            if (riven && Array.isArray(riven.stats)) {
                for (const stat of riven.stats) addFaction(factionFromStatName(stat.name));
            }
            for (const mod of Array.isArray(build.mods) ? build.mods : []) {
                if (!mod || !mod.name || mod.isRiven) continue;
                addFaction(factionFromModName(mod.name));
            }
            if (factionNames.size === 1 && factionNames.has('grineer')) addFaction('Corpus');

            for (const [norm, faction] of factionNames) {
                if (norm === 'grineer') continue; // the default scenario covers it
                const found = findPresetForFaction(norm);
                if (!found) {
                    warnings.push('No enemy preset for faction "' + faction + '" — scenario skipped.');
                    continue;
                }
                // Replicate applyEnemyPreset + updateEnemyPresetStats: presets run
                // at their default level with Steel Path ON; damage_resistance and
                // damage_attenuation fields are applied if present.
                const scaled = scaleEnemyPresetStats(found.preset, {
                    level: Number(found.preset.default_level) || 1,
                    steelPath: true,
                    eximus: false
                });
                // Preset scenarios keep the site's default headshot/attenuation
                // UI state; only hp/armor/shields/faction come from the preset.
                const enemyConfig = Object.assign({}, defaultEnemyConfig, scaled, { faction: found.preset.faction });
                const dr = Number(found.preset.damage_resistance);
                if (Number.isFinite(dr)) {
                    enemyConfig.damageResistanceMultiplier = Math.max(0, 1 - dr);
                }
                const att = found.preset.damage_attenuation;
                if (att && typeof att === 'object') {
                    const mdpt = Number.isFinite(Number(att.mdpt_hp_percent)) ? Number(att.mdpt_hp_percent) : 17.5;
                    const mdps = Number.isFinite(Number(att.mdps_hp_percent)) ? Number(att.mdps_hp_percent) : 30;
                    const statusCap = Number(att.status_cap);
                    enemyConfig.attenuationEnabled = true;
                    enemyConfig.attenuationMdpt = enemyConfig.hp * (mdpt / 100);
                    enemyConfig.attenuationMdps = enemyConfig.hp * (mdps / 100);
                    enemyConfig.attenuationStatusCap = Number.isFinite(statusCap) && statusCap >= 0 ? statusCap : -1;
                }
                scenarios.push({
                    label: found.name, faction: found.preset.faction, presetName: found.name,
                    enemyConfig
                });
            }
        }

        // ---- stance combo (mirrors updateStanceComboOptions) ----
        // The site sims Melee with a real stance combo from its dropdown;
        // null made the wasm run a stanceless pattern with no stance CO data.
        // Resolved lazily on the first variant so it can follow the ACTUAL
        // fire mode (req.fireMode override): a Slam Attack run must pair
        // with the stance's Slam combo, not the Normal Attack default.
        let selectedStanceCombo = null;
        let stanceComboResolved = false;
        const resolveStanceCombo = (modeName) => {
            if (stanceComboResolved) return;
            stanceComboResolved = true;
            if (build.type !== 'Melee') return;
            const stanceContext = getEffectiveStanceContext(build, weaponData);
            if (!stanceContext) return;
            let combosToShow = [];
            if (typeof modeName === 'string' && modeName.startsWith('custom:')) {
                combosToShow = stanceContext.combos;
            } else if (modeName === 'Normal Attack') {
                const normalComboTypes = ['Neutral', 'Forward', 'Block', 'Forward Block'];
                combosToShow = stanceContext.combos.filter(c => normalComboTypes.includes(c.combo));
            } else if (modeName === 'Slam Attack') {
                combosToShow = stanceContext.combos.filter(c => c.combo === 'Slam');
            } else if (modeName === 'Slide Attack') {
                combosToShow = stanceContext.combos.filter(c => c.combo === 'Slide');
            } else if (modeName === 'Heavy Attack') {
                combosToShow = stanceContext.combos.filter(c => c.combo === 'Heavy');
            }
            if (combosToShow.length > 0) {
                const desired = build.stance && build.stance.combo &&
                    combosToShow.some(c => c.combo === build.stance.combo)
                    ? build.stance.combo
                    : combosToShow[0].combo;
                selectedStanceCombo = desired;
            }
        };

        // ---- slot roles from the baseline build ----
        const slotConfig = getSlotConfigForBuild(build, weaponData);
        const roles = getSlotRoleList(slotConfig);

        // getSlotConfigForBuild normalized the build (ensureBuildFeatureDefaults),
        // which auto-generates the site's melee reach layout — layers 1m apart,
        // making a reach mod worth only ~20% in the sim, so the sweep keeps
        // offering the reach slot as the "best" riven swap. Spread the layers to
        // 2m apart (user decision 2026-10-05): reach becomes worth ~50% and the
        // slot stops being suggested (verified: Nami Solo reach loss 20% -> 50.5%).
        // Only the auto-generated layout is spread; user-arranged AoE states
        // (no autoGeneratedDefault) are left as-is. On-kill chain melees keep
        // the site's packed layout — their damage chains between closely
        // packed dummies, and spreading breaks that: Dual Ichor 41.0M -> 18.2M,
        // Okina Prime 72.5M -> 30.9M baseline, with the reach slot suddenly
        // suggested again (the site's getOnKillEffectEligibility names).
        const onKillMeleeNames = ['Spinnerex', 'Okina', 'Okina Prime', 'Dual Ichor'];
        const targetDummyState = build.targetDummyState;
        if (build.type === 'Melee' && !onKillMeleeNames.includes(build.itemName)
            && targetDummyState
            && targetDummyState.mode === 'aoe'
            && targetDummyState.autoGeneratedDefault) {
            const spreadTargets = Array.isArray(targetDummyState.aoePreset?.targets)
                ? targetDummyState.aoePreset.targets
                : [];
            // Site coords are normalized over a 100m arena: x_m = (x - 0.5) * 100.
            // Layer 1 sits just past base range; each further layer adds 1m.
            // Re-space every layer beyond the first to 2m apart from layer 1's
            // anchor (the origin dummy at x_m = 0 stays).
            let firstLayerX = null;
            for (const target of spreadTargets) {
                if (!target || target.targetKind === 'tornado') continue;
                const xMeters = ((target.x || 0.5) - 0.5) * 100;
                if (xMeters > 0 && (firstLayerX === null || xMeters < firstLayerX)) {
                    firstLayerX = xMeters;
                }
            }
            if (firstLayerX !== null) {
                for (const target of spreadTargets) {
                    if (!target || target.targetKind === 'tornado') continue;
                    const xMeters = ((target.x || 0.5) - 0.5) * 100;
                    if (xMeters <= 0) continue;
                    target.x = 0.5 + (firstLayerX + 2 * (xMeters - firstLayerX)) / 100;
                }
            }
        }
        // Mods on the bot's locked list are never offered as riven swap
        // targets (e.g. Acid Shells — its value is AoE on-kill damage the
        // single-target sim can't see, so any swap looks "free").
        const lockedModNames = new Set(
            (Array.isArray(req.lockedMods) ? req.lockedMods : []).map(n => String(n))
        );
        const candidates = [];
        const skippedSlots = [];
        const lockedSlots = [];
        for (let i = 0; i < build.mods.length; i++) {
            const mod = build.mods[i];
            if (mod === null || mod === undefined) continue;
            const role = roles[i];
            if (!role || !String(role).startsWith('main-')) {
                skippedSlots.push({ index: i, role: role || 'unknown', replaced: mod.name || ('Slot ' + (i + 1)) });
                continue;
            }
            if (mod.isRiven) continue;
            if (lockedModNames.has(mod.name)) {
                lockedSlots.push({ index: i, role, replaced: mod.name || ('Slot ' + (i + 1)) });
                continue;
            }
            candidates.push({ index: i, role, replaced: mod.name || ('Slot ' + (i + 1)) });
        }
        if (skippedSlots.length > 0) {
            const desc = skippedSlots.map(s => 'slot ' + (s.index + 1) + ' (' + s.replaced + ')').join(', ');
            warnings.push('Skipped non-main slots: ' + desc + '.');
        }
        if (lockedSlots.length > 0) {
            const desc = lockedSlots.map(s => 'slot ' + (s.index + 1) + ' (' + s.replaced + ')').join(', ');
            warnings.push('Locked mods never offered as replacement slots: ' + desc + '.');
        }

        const missingMods = [];
        for (const mod of build.mods) {
            if (!mod || mod.isRiven) continue;
            if (!AppState.modMap.has(mod.name)) missingMods.push(mod.name);
        }

        // ---- sim plumbing (mirrors calculateLuckAveragedDps exactly) ----
        let staticToken = null;
        let fireModeWarned = false;
        let fireModes = null;         // weapon's available fire modes (for the dropdown)
        let simulatedFireMode = null; // the mode actually simmed
        const runVariant = (variantBuild, scenario) => {
            AppState.activeConditionals = variantBuild.activeConditionals || {};
            // Mirror site L12380-12381: builds may carry primed statuses
            // (externalStatuses) that Condition Overload counts, and external
            // buffs (ext_serration, nourish, ...) that getConditionalStats reads
            // from AppState — without these syncs both are dropped.
            AppState.externalStatuses = Array.isArray(variantBuild.externalStatuses)
                ? variantBuild.externalStatuses
                : [];
            AppState.externalBuffs = Array.isArray(variantBuild.externalBuffs)
                ? variantBuild.externalBuffs
                : [];
            __ENEMY_HOLDER__.config = scenario.enemyConfig;
            const stats = getStatsForBuild(variantBuild);
            const weaponStats = stats.weaponStats;
            const conditionalStats = getConditionalStats(variantBuild);
            let modeName = getCurrentSelectedFireModeName(variantBuild);
            // Headless there is no dpsFiringModeSelect DOM value, so the
            // site function always returns fire_modes[0]. req.fireMode
            // lets the caller pick (e.g. "Incarnon Form" for builds with
            // the incarnon active — the site's 20M Thrax number IS that
            // mode); unknown modes fall back with a warning.
            if (typeof req.fireMode === 'string' && req.fireMode) {
                if (weaponStats.some(m => m && m.mode_name === req.fireMode)) {
                    modeName = req.fireMode;
                } else if (!fireModeWarned) {
                    fireModeWarned = true;
                    warnings.push('Fire mode "' + req.fireMode + '" not found on ' +
                        (req.weapon || variantBuild.itemName) + '; simmed "' + modeName + '".');
                }
            }
            if (fireModes === null) {
                fireModes = [];
                const seenModes = new Set();
                for (const m of weaponStats) {
                    if (m && typeof m.mode_name === 'string' && !seenModes.has(m.mode_name)) {
                        seenModes.add(m.mode_name);
                        fireModes.push(m.mode_name);
                    }
                }
            }
            simulatedFireMode = modeName;
            resolveStanceCombo(modeName);

            const inputData = {
                weaponStats,
                enemyConfig: scenario.enemyConfig,
                build: prepareBuildForWasm(variantBuild),
                simulationParams: {
                    maxTime: 5,
                    comboOverride: null,
                    fireModeOverride: null,
                    stanceOverride: null,
                    selectedModeName: modeName,
                    selectedStanceCombo: selectedStanceCombo,
                    useAccurateAmmo: computeUseAccurateAmmo(weaponStats, modeName, false),
                    initialCombo: capComboCount(
                        getInitialCombo(variantBuild) + (conditionalStats.initialCombo || 0) +
                        (AppState.lastIncarnonInitialComboBonus || 0)
                    ),
                    arcaTitronStacks: conditionalStats.arcaTitronStacks || 0,
                    cedoPassive: conditionalStats.cedoPassive || false,
                    cernosPrimeHeadshot: conditionalStats.cernosPrimeHeadshot || false,
                    venkaPrimePassive: conditionalStats.venkaPrimePassive || false,
                    harmonyPassive: conditionalStats.harmonyPassive || false,
                    armorStripPerHit: conditionalStats.armorStripPerHit || 0
                },
                appState: prepareAppStateForWasm({
                    externalStatuses: AppState.externalStatuses,
                    activeConditionals: AppState.activeConditionals,
                    weaponData,
                    stances: AppState.stances,
                    mode_combo_gain_overrides: AppState.modeComboGainOverrides,
                    mods: AppState.mods,
                    co_data: AppState.co_data,
                    stance_co_data: AppState.stance_co_data,
                    conditionalStats,
                    incarnonData: AppState.incarnons.find(i => i.name === variantBuild.itemName) || null
                }),
                generateDebugLog: false,
                omitDebugLog: true
            };
            applyAoeSimulationParams(inputData.simulationParams, variantBuild);

            const wasmInputData = sanitizeWasmInputData(inputData);

            let wasmInputString;
            if (staticToken === null) {
                // Cache a static appState (blank conditionalStats) once; per-variant
                // calls then pass appStateRef + their own conditionalStats — the
                // site's own protocol, ~4x faster than resending the full appState.
                const staticAppState = Object.assign({}, wasmInputData.appState, { conditionalStats: null });
                const token = getWasmAppStateToken(staticAppState);
                if (Number.isInteger(token) && token > 0 && typeof Module.cache_app_state === 'function') {
                    try {
                        const cacheResult = JSON.parse(Module.cache_app_state(token, JSON.stringify(staticAppState)));
                        if (cacheResult && cacheResult.ok) staticToken = token;
                    } catch (cacheErr) {
                        staticToken = null;
                    }
                }
            }
            if (staticToken !== null) {
                const withoutAppState = Object.assign({}, wasmInputData);
                delete withoutAppState.appState;
                wasmInputString = JSON.stringify(Object.assign({}, withoutAppState, {
                    appStateRef: staticToken,
                    conditionalStats: wasmInputData.appState.conditionalStats
                }));
            } else {
                wasmInputString = JSON.stringify(wasmInputData);
            }

            const dpsValues = [];
            for (let i = 0; i < SAMPLES; i++) {
                Module.seed_rng((seedBase + i) >>> 0);
                const resultJsonString = Module.calculate_dps_wasm(wasmInputString);
                const results = JSON.parse(resultJsonString);
                if (results.error) continue;
                dpsValues.push(Number(results.avgDps || 0) + getEnkausVisualDpsBonus(results, scenario.enemyConfig, 5, inputData));
            }
            if (dpsValues.length === 0) {
                throw new Error('All sim samples failed for this variant');
            }
            const n = dpsValues.length;
            const mean = dpsValues.reduce((a, b) => a + b, 0) / n;
            const variance = n > 1
                ? dpsValues.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n - 1)
                : 0;
            return {
                dps: mean,
                sd: Math.sqrt(variance),
                cvPct: mean > 0 ? (Math.sqrt(variance) / mean) * 100 : 0,
                samples: n,
                modeName
            };
        };

        // ---- scenario sweep: one pass with the build's conditionals as
        // stored (site default), one with every conditional forced off.
        // getStatsForBuild auto-activates any build conditional that has
        // no entry in activeConditionals, so "off" must EXPLICITLY set
        // {isActive: false, stacks: 0, auto: false} for every conditional
        // item in the build (auto: false also stops incarnon defaults
        // from reasserting). ----
        const conditionalsOff = (b) => {
            const off = {};
            const force = (key) => { off[key] = { isActive: false, stacks: 0, auto: false }; };
            for (const key of Object.keys(b.activeConditionals || {})) force(key);
            const allCond = [
                ...(AppState.conditionals.galvanized_mods || []),
                ...(AppState.conditionals.misc_mods || []),
                ...(AppState.conditionals.arcanes || [])
            ];
            const itemNames = new Set([
                ...(Array.isArray(b.mods) ? b.mods : []).filter(m => m && m.name).map(m => m.name),
                ...(Array.isArray(b.arcanes) ? b.arcanes : []).filter(Boolean)
            ]);
            for (const c of allCond) {
                if (c && itemNames.has(c.name)) force(c.name);
            }
            return off;
        };

        const sweepScenario = (scenario, variantBuild) => {
            currentStage = 'baseline';
            const baseline = runVariant(variantBuild, scenario);
            const slots = [];
            if (riven) {
                for (const cand of candidates) {
                    currentStage = 'variant';
                    const rivenBuild = JSON.parse(JSON.stringify(variantBuild));
                    rivenBuild.mods[cand.index] = riven;
                    const res = runVariant(rivenBuild, scenario);
                    const deltaPct = baseline.dps > 0 ? ((res.dps - baseline.dps) / baseline.dps) * 100 : 0;
                    slots.push({
                        index: cand.index,
                        role: cand.role,
                        replaced: cand.replaced,
                        dps: res.dps,
                        deltaPct,
                        deltaSdPct: baseline.dps > 0
                            ? (Math.sqrt(res.sd * res.sd + baseline.sd * baseline.sd) / baseline.dps) * 100
                            : 0
                    });
                    if (Math.abs(deltaPct) > 150) {
                        warnings.push('Slot ' + (cand.index + 1) + ' replaces ' + cand.replaced + ', which contributes little in this scenario — a large delta is expected there.');
                    }
                }
            }
            let best = null;
            for (const s of slots) {
                if (s.deltaPct > 0 && (!best || s.deltaPct > best.deltaPct)) best = s;
            }
            return { baseline, slots, best };
        };

        const scenarioResults = [];
        const scenarioTimings = [];
        for (const scenario of scenarios) {
            const tScenario = Date.now();
            const withCond = sweepScenario(scenario, build);
            let withoutCond = null;
            const off = conditionalsOff(build);
            if (Object.keys(off).length > 0) {
                const bareBuild = JSON.parse(JSON.stringify(build));
                bareBuild.activeConditionals = off;
                withoutCond = sweepScenario(scenario, bareBuild);
            }
            scenarioTimings.push({
                label: scenario.label,
                ms: Date.now() - tScenario,
                variants: (withCond.slots.length + 1) * (withoutCond ? 2 : 1)
            });
            scenarioResults.push({
                faction: scenario.faction,
                preset: scenario.presetName,
                label: scenario.label,
                baseline: withCond.baseline,
                slots: withCond.slots,
                best: withCond.best ? {
                    index: withCond.best.index, role: withCond.best.role, replaced: withCond.best.replaced,
                    dps: withCond.best.dps, deltaPct: withCond.best.deltaPct
                } : null,
                noConditionals: withoutCond ? {
                    baseline: withoutCond.baseline,
                    slots: withoutCond.slots,
                    best: withoutCond.best ? {
                        index: withoutCond.best.index, role: withoutCond.best.role, replaced: withoutCond.best.replaced,
                        dps: withoutCond.best.dps, deltaPct: withoutCond.best.deltaPct
                    } : null
                } : null
            });
        }

        if (riven && Array.isArray(riven.stats)) {
            for (const stat of riven.stats) {
                const faction = factionFromStatName(stat.name);
                if (faction) {
                    warnings.push('Faction stat "' + stat.name + '" only contributes vs ' + faction + ' targets (0% on other factions).');
                }
            }
            if (rivenType && AppState.riven_stats && AppState.riven_stats[rivenType]) {
                const known = AppState.riven_stats[rivenType];
                for (const stat of riven.stats) {
                    if (!(stat.name in known)) {
                        warnings.push('Riven stat "' + stat.name + '" is not in the ' + rivenType + ' riven stat table — it will contribute nothing.');
                    }
                }
            }
        }

        return JSON.stringify({
            ok: true,
            weapon: req.weapon,
            buildTitle: req.buildTitle || build.itemName,
            buildSource: req.buildSource || 'unknown',
            rivenType,
            fireMode: simulatedFireMode,
            fireModes: fireModes || [],
            scenarios: scenarioResults,
            missingMods,
            warnings: [...new Set(warnings)],
            timingMs: { totalMs: Date.now() - t0, scenarios: scenarioTimings }
        });
    } catch (e) {
        return JSON.stringify({
            ok: false,
            stage: currentStage,
            error: String((e && e.message) || e),
            stack: String((e && e.stack) || '')
        });
    }
})();
`;

async function main() {
    let request;
    try {
        request = JSON.parse(fs.readFileSync(0, 'utf8'));
    } catch (e) {
        fail('request', e);
    }

    installShim();

    let scriptSrc;
    try {
        scriptSrc = fs.readFileSync(request.scriptPath, 'utf8').replace(/^import[^\n]*\n/, '');
    } catch (e) {
        fail('boot', e);
    }
    try {
        vm.runInThisContext(scriptSrc);
    } catch (e) {
        fail('boot', e);
    }

    let apiData;
    try {
        apiData = JSON.parse(fs.readFileSync(request.apiDataPath, 'utf8'));
    } catch (e) {
        fail('boot', e);
    }
    globalThis.__API_DATA__ = apiData;
    globalThis.__REQUEST__ = request;
    globalThis.__ENEMY_HOLDER__ = { config: null };
    try {
        vm.runInThisContext(BOOT_SRC);
    } catch (e) {
        fail('boot', e);
    }

    let Module;
    try {
        const createDpsModule = require(request.wasmJsPath);
        Module = await createDpsModule({ wasmBinary: fs.readFileSync(request.wasmPath) });
    } catch (e) {
        fail('boot', e);
    }
    globalThis.__MODULE__ = Module;

    let resultJson;
    try {
        resultJson = vm.runInThisContext(COMPUTE_SRC);
    } catch (e) {
        fail('sim', e);
    }

    const result = JSON.parse(resultJson);
    console.log(JSON.stringify(result));
    if (!result.ok) process.exit(1);
}

main().catch((e) => fail('fatal', e));
