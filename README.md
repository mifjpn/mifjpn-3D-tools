# Mifjpn 3D Tools & Weapons PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_Edition-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Arsenal](https://img.shields.io/badge/3D_Attachables-47_Tools_%26_Weapons-0284c7?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **47-Item 3D Attachable Arsenal & 128x128 Forged Metal / Crystal PBR Tool Overlay (`Mifjpn-3D-Tools-Bedrock.mcpack`)** engineered from scratch for **Minecraft Bedrock Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部アセットを一切使用せず、**26.x の銅（Copper）ティアおよび槍（Spear）・メイス（Mace）・トライデントを含む全47種の統合版ネイティブ 3D Attachable 手持ちジオメトリ**と、128x128 鍛造金属・結晶・木目 PBR アイテムテクスチャ一式（`_normal` / `_mer`）を `NumPy` + `Pillow` から完全自動合成する立体ツール＆武器 PBR パック（MITライセンス）です。*(弓＆矢は [`Mifjpn-Bow-Arrow-betrock`](https://github.com/mifjpn/Mifjpn-Bow-Arrow-betrock) と競合しないよう分離設計されています)*

---

## Key Features / 技術仕様

* **47 Native Bedrock 3D Attachable Tools & Weapons (`attachables/` + `models/entity/*.geo.json`)**
  * **7 Complete Material Tiers × 6 Tool Classes (42 Items)**: `wooden`, `stone`, **`copper`**, `iron`, `golden`, `diamond`, and `netherite` across `sword`, `pickaxe`, `axe`, `shovel`, `hoe`, and **`spear`**.
  * **5 Specialist Implements**: `mace` (3D heavy core + flanges), `trident`, `shears`, `flint_and_steel`, and `brush`.
* **128x128 Forged Metal, Crystalline & Timber PBR (`_normal` + `_mer` + `.texture_set.json`)**
  * DirectX (`-Y`) fuller bevels, leather-wrapped grip relief, hammered copper/steel/gold/netherite specular metalness (`M=232..245`), and crystalline luminescence on Diamond, Heavy Core Mace, and Trident (`E=42..65`).

---

## Architecture / モジュール構成

| Path | Description |
| :--- | :--- |
| **`Mifjpn-3D-Tools-Bedrock.mcpack`** | Compiled Bedrock 26.0+ 47-tool 3D attachable & 128x PBR overlay |
| `Mifjpn-3D-Tools-Bedrock/` | Unpacked 11 3D `.geo.json` profiles, 47 attachables, PBR textures & `pack_icon.png` |
| `tools_solver.py` | Noise perturbation, segment SDF & DirectX (`-Y`) normal/MER serializer |
| `tools_assets.py` | 7-tier + 5-special 3D `.geo.json` / attachable builder, 3D UV atlases & 47 128x PBR items |
| `build_tools_bedrock.py` | Clean build & `.mcpack` packager |

---

## Installation & Load Order / 導入と推奨ロード順

Import `Mifjpn-3D-Tools-Bedrock.mcpack` into Minecraft Bedrock Edition 26.0+ and place it **above** your base texture pack in **Active Resource Packs**:
（`.mcpack` を開くと、統合版へのインポートができます。リソースパック画面でベーステクスチャより**上**に配置してください）

1. **[`Mifjpn-PT-Clouds-Refurbish-Bedrock-Shader.mcpack`](https://github.com/mifjpn/mifjpn-pt-clouds-refurbish-addon)** *(or Clouds / Standard PT shader)*
2. **`Mifjpn-3D-Tools-Bedrock.mcpack`** — *47 3D attachable tools/weapons & 128x forged PBR*
3. **[`Mifjpn-Bow-Arrow-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-Bow-Arrow-betrock)** *(128x 3D-relief bow & arrow PBR overlay)*
4. **[`Mifjpn-3DRail-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-3DRail-bedrock)** *(3D handheld rails & 128x track PBR)*
5. **[`Mifjpn-3D-Ladder-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-3D-Ladder-bedrock)** *(3D handheld ladder & 128x cedar-iron PBR)*
6. **[`Mifjpn-3D-Food-Bedrock.mcpack`](https://github.com/mifjpn/mifjpn-3d-Food-betrock)** *(3D attachable handheld foods & 128x culinary PBR)*
7. **[`Mifjpn-3D-Exp-Bedrock.mcpack`](https://github.com/mifjpn/mifjpn-3D-Exp-bedrock)** *(3D polyhedral experience crystals & Lissajous orbital PBR)*
8. **[`Mifjpn-3D-Bottles-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-3D-bottols-bedrock)** *(3D attachable flasks & 128x refractive PBR bottles)*
9. **[`Mifjpn-Fire3D-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-Fire3D-bedrock)** *(3D-relief fire & campfire PBR overlay)*
10. **[`Mifjpn-x128-FastLeaves.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Optional opaque foliage overlay)*
11. **[`Mifjpn-x128-Texture.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Base 128x128 PBR material pack)*

---

## License

MIT License
