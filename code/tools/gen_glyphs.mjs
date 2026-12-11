#!/usr/bin/env node
// 生成 glyphs.ixx：把界面用字（app/**/*.ixx|cpp）与音色库词条（目录名 + source.txt 前 400 字）
// 里的非 ASCII 码点合并成 MKUI Glyph 范围对，避免字体图集缺字。
//
//   node code/tools/gen_glyphs.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const appRoot = path.resolve(here, "..");
const srcRoot = path.join(appRoot, "app");
const voicesDir = process.env.VOC_VOICES_DIR
	|| path.resolve(appRoot, "..", "voices");

const cps = new Set();
const addText = (t) => {
	for (const ch of t) {
		const cp = ch.codePointAt(0);
		if (cp > 0x7f && cp <= 0xffff) cps.add(cp);
	}
};
const walk = (dir) => {
	for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
		const p = path.join(dir, ent.name);
		if (ent.isDirectory()) walk(p);
		else if (/\.(ixx|cpp)$/.test(ent.name)) addText(fs.readFileSync(p, "utf8"));
	}
};
walk(srcRoot);
const gsvCore = path.resolve(appRoot, "backend/inference/models/gsv/common/src/core");
for (const name of ["gsv_i18n.cpp", "gsv_i18n_data.inc", "gsv_desktop_terms.inc"]) {
    addText(fs.readFileSync(path.join(gsvCore, name), "utf8"));
}

let voiceCount = 0;
if (fs.existsSync(voicesDir)) {
	for (const name of fs.readdirSync(voicesDir)) {
		voiceCount++;
		addText(name);
		try { addText(fs.readFileSync(path.join(voicesDir, name, "source.txt"), "utf8").slice(0, 400)); } catch { }
	}
}

const sorted = [...cps].sort((a, b) => a - b);
const ranges = [];
for (const cp of sorted) {
	const last = ranges[ranges.length - 1];
	if (last && cp === last[1] + 1) last[1] = cp;
	else ranges.push([cp, cp]);
}
const hex = (v) => "0x" + v.toString(16).toUpperCase();
const body = [];
for (let i = 0; i < ranges.length; i += 6) {
	body.push("\t" + ranges.slice(i, i + 6)
		.map(([a, b]) => hex(a) + ", " + hex(b))
		.join(", ") + ",");
}
const out = `export module voc.gui.theme.glyphs;
import std;
import mkui;

// 自动生成，勿手改：node code/tools/gen_glyphs.mjs
// 内容 = 界面用字 + 音色库词条（mkui Glyph 范围对，0 结尾）

export namespace voc::ui {

inline const Mk::wg2::Glyph kGlyphs[] = {
${body.join("\n")}
\t0
};

} // namespace voc::ui
`;
fs.writeFileSync(path.join(srcRoot, "gui", "theme", "glyphs.ixx"), out, "utf8");
console.log(`glyphs.ixx: ${sorted.length} codepoints / ${ranges.length} ranges / ${voiceCount} voices`);
