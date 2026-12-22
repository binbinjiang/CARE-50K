#!/usr/bin/env node
/**
 * Batch SMILES canonicalizer backed by RDKit.js (WebAssembly).
 *
 * Why this exists: on the target Windows host the native CPython RDKit
 * extension (`rdBase.pyd` etc.) is unsigned and blocked by the OS
 * application-control policy ("应用程序控制策略已阻止此文件"). RDKit.js ships
 * the same RDKit C++ core compiled to WASM, so no native DLL is loaded.
 * Both the UAlign official evaluator and this project's scorer canonicalize
 * gold and predicted SMILES with the SAME function, so the equality test is
 * invariant to the RDKit build version as long as canonicalization is
 * deterministic and molecule-equivalence preserving.
 *
 * Input : --input  <file.json>  : JSON array of raw SMILES strings
 * Output: --output <file.json> : JSON array of canonical SMILES strings or null
 *         --version            : print the RDKit.js version and exit
 *
 * Atom-map numbers (":N]" inside bracket atoms) are removed before parsing,
 * matching UAlign's `clear_map_number`. Fragments are sorted by
 * (length, lexicographic) exactly like UAlign's `canonical_smiles`.
 * Invalid / empty SMILES produce null (an incorrect candidate).
 */
'use strict';

const fs = require('fs');
const initRDKitModule = require('@rdkit/rdkit');

const AMAP_RE = /:\d+\]/g;

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) out[argv[i]] = argv[i + 1];
  return out;
}

function main(RDKit, args) {
  if (Object.prototype.hasOwnProperty.call(args, '--version')) {
    process.stdout.write(RDKit.version() + '\n');
    return;
  }
  const inputPath = args['--input'];
  const outputPath = args['--output'];
  if (!inputPath || !outputPath) {
    throw new Error('usage: node canonicalize.cjs --input in.json --output out.json');
  }
  const mode = args['--mode'] || 'whole';
  if (!['whole', 'per-fragment'].includes(mode)) {
    throw new Error('--mode must be whole or per-fragment');
  }
  const smiles = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
  if (!Array.isArray(smiles)) throw new Error('input must be a JSON array of strings');

  function canonWhole(stripped) {
    let mol = null;
    try {
      mol = RDKit.get_mol(stripped);
      if (!mol) return null;
      const canon = mol.get_smiles();
      if (!canon) return null;
      const parts = canon.split('.').sort((a, b) => {
        if (a.length !== b.length) return a.length - b.length;
        return a < b ? -1 : a > b ? 1 : 0;
      });
      return parts.join('.');
    } catch (e) {
      return null;
    } finally {
      if (mol) mol.delete();
    }
  }

  function canonPerFragment(fragments) {
    const parts = [];
    for (const frag of fragments) {
      let mol = null;
      try {
        mol = RDKit.get_mol(frag.replace(AMAP_RE, ']'));
        if (!mol) return null;
        const canon = mol.get_smiles();
        if (!canon) return null;
        parts.push(canon);
      } catch (e) {
        return null;
      } finally {
        if (mol) mol.delete();
      }
    }
    return parts.sort().join('.');
  }

  const canonical = new Array(smiles.length).fill(null);
  // Cache by raw string: the same SMILES frequently appears in GT and predictions.
  const cache = new Map();
  for (let i = 0; i < smiles.length; i++) {
    const raw = smiles[i];
    if (cache.has(raw)) {
      canonical[i] = cache.get(raw);
      continue;
    }
    let value = null;
    if (typeof raw === 'string' && raw.trim()) {
      const fragments = raw.split('.');
      if (fragments.every((f) => f.trim())) {
        value = mode === 'whole'
          ? canonWhole(fragments.map((f) => f.replace(AMAP_RE, ']')).join('.'))
          : canonPerFragment(fragments);
      }
    }
    cache.set(raw, value);
    canonical[i] = value;
  }
  fs.writeFileSync(outputPath, JSON.stringify(canonical), 'utf8');
}

initRDKitModule().then((RDKit) => {
  main(RDKit, parseArgs(process.argv.slice(2)));
}).catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
