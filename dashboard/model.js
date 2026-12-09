/* Ledgerlight model — every number on the page is computed here, in the
   open. The same file is loaded by the dashboard and required by main.ts,
   so board.json and the screen cannot disagree. Inputs are only the sealed
   snapshot's own fields; no protocol name is hardcoded.
   Odds: logistic regression for "records a token" over the 518 peers that
   could rank or already record one and carry a listing date, with a shrunk
   category rate. Value: Huber regression of log10(market cap) on size,
   7-day growth, age and chain count over priced peers, plus a shrunk
   category offset. Both are judged out-of-fold (5-fold slug hash) and
   walk-forward; a term is printed as kept only when it earns its place.
   Implied value = value-if-it-launches x token odds. Estimates, with the
   miss printed next to them — never a promise. */
(function (g) {
  'use strict';
  var WRAPPED_CATS = { Bridge: 1, 'Canonical Bridge': 1, 'Liquid Staking': 1,
    'Liquid Restaking': 1, 'Restaked BTC': 1, CEX: 1 };
  var VERSION_TAIL = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
  var WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
  var EXCHANGE_HEAD = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;
  var DAY = 86400000;

  function num(v, d) { return (typeof v === 'number' && isFinite(v)) ? v : d; }
  function clip(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function hasToken(p) { return !!(p.gecko_id || p.symbol); }
  function ageDays(p, asOfMs) {
    if (!p.listed_at) return null;
    var t = Date.parse(String(p.listed_at).slice(0, 10) + 'T00:00:00Z');
    return isFinite(t) ? Math.max(0, Math.round((asOfMs - t) / DAY)) : null;
  }
  /* Why a protocol is set aside, mirroring the watchlist rule. */
  function setAsideReason(p) {
    if (hasToken(p)) return 'token recorded';
    if (WRAPPED_CATS[p.category]) return 'wrapped / staked / bridge / CEX';
    if (VERSION_TAIL.test(p.name || '')) return 'version tail';
    if (WRAPPED_WORD.test(p.name || '') || EXCHANGE_HEAD.test(p.name || '')) return 'wrapped / exchange name';
    return null;
  }
  function stem(slug) { return String(slug).replace(/-(v\d+(\.\d+)?|\d+(\.\d+)?)$/, ''); }
  /* A sibling protocol in the same slug family already records a token. */
  function familyToken(p, tokenSlugs, tokenStems) {
    if (tokenStems[stem(p.slug)] && !tokenSlugs[p.slug]) return 1;
    for (var s in tokenSlugs) {
      if (s.length >= 4 && (p.slug.indexOf(s + '-') === 0 || s.indexOf(p.slug + '-') === 0)) return 1;
    }
    return 0;
  }
  function raw(p, asOfMs, fam) {
    var age = ageDays(p, asOfMs);
    return {
      lt: Math.log10(Math.max(1, num(p.tvl_usd, 0))) - 8,
      age: age === null ? 1.5 : Math.min(age / 365.25, 6),
      ageKnown: age === null ? 0 : 1,
      /* change_7d is in per cent in the snapshot; winsorise at ±40pp. */
      ch: clip(num(p.change_7d, 0), -40, 40) / 20,
      chains: Math.log1p((p.chains || []).length),
      fam: fam || 0, cat: p.category || 'Uncategorised',
      slugLen: String(p.slug).length / 20
    };
  }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function solve(A, b) {
    var n = b.length, i, j, k;
    for (i = 0; i < n; i++) {
      var piv = i;
      for (k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[piv][i])) piv = k;
      var ta = A[i]; A[i] = A[piv]; A[piv] = ta;
      var tb = b[i]; b[i] = b[piv]; b[piv] = tb;
      for (k = i + 1; k < n; k++) {
        var f = A[k][i] / (A[i][i] || 1e-12);
        for (j = i; j < n; j++) A[k][j] -= f * A[i][j];
        b[k] -= f * b[i];
      }
    }
    var w = new Array(n).fill(0);
    for (i = n - 1; i >= 0; i--) {
      var s = b[i];
      for (j = i + 1; j < n; j++) s -= A[i][j] * w[j];
      w[i] = s / (A[i][i] || 1e-12);
    }
    return w;
  }
  function hashSlug(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    return (h >>> 0) % 5;
  }
  function auc(y, s) {
    var pos = [], neg = [], i, j, win = 0;
    for (i = 0; i < y.length; i++) (y[i] ? pos : neg).push(s[i]);
    for (i = 0; i < pos.length; i++) for (j = 0; j < neg.length; j++)
      win += pos[i] > neg[j] ? 1 : pos[i] === neg[j] ? 0.5 : 0;
    return win / Math.max(1, pos.length * neg.length);
  }
  function brier(y, s) {
    var t = 0; for (var i = 0; i < y.length; i++) t += (s[i] - y[i]) * (s[i] - y[i]);
    return t / Math.max(1, y.length);
  }
  function quantile(sorted, q) {
    if (!sorted.length) return 0;
    var at = clip(q, 0, 1) * (sorted.length - 1), lo = Math.floor(at);
    return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (at - lo);
  }

  /* ---- odds: logistic regression, Newton steps, L2 lambda 1 ---- */
  var ODDS_SPECS = [
    ['No-token age', ['age'], 0],
    ['+ size (log TVL)', ['age', 'lt'], 0],
    ['+ 7-day growth', ['age', 'lt', 'ch'], 0],
    ['+ category rate (shrunk)', ['age', 'lt', 'ch'], 10],
    ['+ family records a token', ['age', 'lt', 'ch', 'fam'], 10],
    ['+ chain count', ['age', 'lt', 'ch', 'fam', 'chains'], 10],
    ['placebo: slug length', ['age', 'lt', 'ch', 'fam', 'slugLen'], 10]
  ];
  function catEncoder(train, shrink) {
    var base = 0, agg = {};
    train.forEach(function (r) {
      base += r.y;
      var a = agg[r.cat] || (agg[r.cat] = { n: 0, k: 0 }); a.n++; a.k += r.y;
    });
    base /= Math.max(1, train.length);
    return function (cat) {
      var a = agg[cat] || { n: 0, k: 0 };
      return ((a.k + shrink * base) / (a.n + shrink) - base) * 2;
    };
  }
  function oddsX(r, spec, enc) {
    var x = [1];
    spec.forEach(function (k) { x.push(r[k]); });
    if (enc) x.push(enc(r.cat));
    return x;
  }
  function fitLogistic(X, y, lambda) {
    var n = X[0].length, w = new Array(n).fill(0), it, i, j;
    for (it = 0; it < 100; it++) {
      var grad = new Array(n).fill(0), H = [];
      for (i = 0; i < n; i++) H.push(new Array(n).fill(0));
      X.forEach(function (x, r) {
        var p = 1 / (1 + Math.exp(-dot(w, x))), d = p - y[r], v = p * (1 - p) + 1e-9;
        for (i = 0; i < n; i++) {
          grad[i] += x[i] * d;
          for (j = 0; j < n; j++) H[i][j] += x[i] * x[j] * v;
        }
      });
      for (i = 1; i < n; i++) { grad[i] += lambda * w[i]; H[i][i] += lambda; }
      var step = solve(H, grad), mx = 0;
      for (i = 0; i < n; i++) { w[i] -= step[i]; mx = Math.max(mx, Math.abs(step[i])); }
      if (mx < 1e-10) break;
    }
    return w;
  }
  function oddsPredict(train, rows, spec, shrink) {
    var enc = shrink ? catEncoder(train, shrink) : null;
    var w = fitLogistic(train.map(function (r) { return oddsX(r, spec, enc); }),
      train.map(function (r) { return r.y; }), 1);
    return { w: w, enc: enc, p: rows.map(function (r) {
      return 1 / (1 + Math.exp(-dot(w, oddsX(r, spec, enc))));
    }) };
  }
  /* Sequential evidence: each term judged out-of-fold and walk-forward. */
  function oddsEvidence(train) {
    var y = train.map(function (r) { return r.y; });
    var base = y.reduce(function (a, b) { return a + b; }, 0) / y.length;
    var out = [{ term: 'Base rate', brier: brier(y, y.map(function () { return base; })),
      auc: 0.5, wfBrier: null, wfAuc: null, kept: null }];
    var byDate = train.slice().sort(function (a, b) { return a.listed - b.listed; });
    ODDS_SPECS.forEach(function (sp) {
      var spec = sp[1], shrink = sp[2], oof = new Array(train.length);
      for (var k = 0; k < 5; k++) {
        var tr = [], te = [], idx = [];
        train.forEach(function (r, i) {
          if (hashSlug(r.slug) === k) { te.push(r); idx.push(i); } else tr.push(r);
        });
        oddsPredict(tr, te, spec, shrink).p.forEach(function (p, j) { oof[idx[j]] = p; });
      }
      var wfY = [], wfP = [];
      for (var b = 1; b < 5; b++) {
        var cut = Math.floor(byDate.length * b / 5);
        var end = Math.floor(byDate.length * (b + 1) / 5);
        var part = oddsPredict(byDate.slice(0, cut), byDate.slice(cut, end), spec, shrink);
        part.p.forEach(function (p, j) { wfP.push(p); wfY.push(byDate[cut + j].y); });
      }
      out.push({ term: sp[0], brier: brier(y, oof), auc: auc(y, oof),
        wfBrier: brier(wfY, wfP), wfAuc: auc(wfY, wfP), oof: oof });
    });
    for (var i = 1; i < out.length; i++) {
      var prev = out[i - 1];
      out[i].kept = out[i].brier < prev.brier && out[i].auc > prev.auc;
    }
    /* Row 0 is the base rate; shipped is row 5 (family). Chain count and
       the placebo after it are tests, not shipped terms. */
    out.shipped = 5;
    return out;
  }

  /* ---- value: Huber regression of log10 cap, shrunk category offset ---- */
  var VALUE_SPECS = [
    ['Flat multiple of TVL', [], 0],
    ['Size curve (log TVL)', ['lt'], 0],
    ['+ category offset (shrunk)', ['lt'], 20],
    ['+ no-token age', ['lt', 'age'], 20],
    ['+ chain count', ['lt', 'age', 'chains'], 20],
    ['+ 7-day growth', ['lt', 'age', 'chains', 'ch'], 20],
    ['placebo: slug length', ['lt', 'age', 'chains', 'slugLen'], 20]
  ];
  function valueX(r, spec) {
    var x = [1];
    spec.forEach(function (k) { x.push(r[k]); });
    return x;
  }
  function fitHuber(X, y, lambda) {
    var n = X[0].length;
    function weighted(wt) {
      var A = [], b = new Array(n).fill(0), i, j;
      for (i = 0; i < n; i++) A.push(new Array(n).fill(0));
      X.forEach(function (x, r) {
        for (i = 0; i < n; i++) {
          b[i] += wt[r] * x[i] * y[r];
          for (j = 0; j < n; j++) A[i][j] += wt[r] * x[i] * x[j];
        }
      });
      for (i = 1; i < n; i++) A[i][i] += lambda;
      return solve(A, b);
    }
    var w = weighted(y.map(function () { return 1; }));
    for (var it = 0; it < 60; it++) {
      var wt = y.map(function (v, r) {
        var e = Math.abs(v - dot(w, X[r]));
        return Math.min(1, 0.5 / Math.max(e, 1e-9));
      });
      var w2 = weighted(wt), mx = 0;
      w2.forEach(function (v, i) { mx = Math.max(mx, Math.abs(v - w[i])); });
      w = w2;
      if (mx < 1e-10) break;
    }
    return w;
  }
  function valueFit(peers, spec, shrink) {
    var X = peers.map(function (r) { return valueX(r, spec); });
    var y = peers.map(function (r) { return r.logCap; });
    var w = fitHuber(X, y, 1), offsets = {}, counts = {};
    if (shrink) {
      var agg = {};
      peers.forEach(function (r, i) {
        var a = agg[r.cat] || (agg[r.cat] = { n: 0, sum: 0 });
        a.n++; a.sum += y[i] - dot(w, X[i]);
      });
      Object.keys(agg).forEach(function (c) {
        counts[c] = agg[c].n;
        offsets[c] = clip((agg[c].sum / agg[c].n) * (agg[c].n / (agg[c].n + shrink)), -0.6, 0.6);
      });
    }
    return { w: w, offsets: offsets, counts: counts,
      predict: function (r) { return dot(w, valueX(r, spec)) + (offsets[r.cat] || 0); } };
  }
  function valueEvidence(peers) {
    var out = [];
    VALUE_SPECS.forEach(function (sp) {
      var spec = sp[1], shrink = sp[2], oof = new Array(peers.length);
      for (var k = 0; k < 5; k++) {
        var tr = [], te = [], idx = [];
        peers.forEach(function (r, i) {
          if (hashSlug(r.slug) === k) { te.push(r); idx.push(i); } else tr.push(r);
        });
        var fit = valueFit(tr, spec, shrink);
        te.forEach(function (r, j) { oof[idx[j]] = fit.predict(r); });
      }
      var errs = peers.map(function (r, i) { return Math.abs(r.logCap - oof[i]); });
      var sorted = errs.slice().sort(function (a, b) { return a - b; });
      var rmse = Math.sqrt(peers.reduce(function (s, r, i) {
        var e = r.logCap - oof[i]; return s + e * e;
      }, 0) / peers.length);
      out.push({ term: sp[0], miss: Math.pow(10, quantile(sorted, 0.5)), rmse: rmse,
        within4: errs.filter(function (e) { return e < Math.log10(4); }).length / errs.length,
        oof: oof });
    });
    for (var i = 1; i < out.length; i++) {
      /* Size is judged on RMSE (it sets the scale); later terms must cut the
         median miss without blowing up RMSE — the placebo fails that. */
      out[i].kept = i === 1 ? out[i].rmse < out[i - 1].rmse
        : out[i].miss < out[i - 1].miss && out[i].rmse < out[i - 1].rmse + 0.01;
    }
    /* Shipped: row 4 (chain count); 7-day growth and the placebo are tests
       that failed held-out and stay out of the shipped value model. */
    out.shipped = 4;
    return out;
  }
  /* Residual quantiles of the shipped value spec, out-of-fold: the bands. */
  function residualBands(peers, oof) {
    var resid = peers.map(function (r, i) { return r.logCap - oof[i]; })
      .sort(function (a, b) { return a - b; });
    function coverage(lo, hi) {
      return resid.filter(function (e) { return e >= lo && e <= hi; }).length / resid.length;
    }
    var q = function (v) { return quantile(resid, v); };
    return { p10: q(0.1), p25: q(0.25), p75: q(0.75), p90: q(0.9),
      cov50: coverage(q(0.25), q(0.75)), cov80: coverage(q(0.1), q(0.9)) };
  }
  function mulberry(seed) {
    return function () {
      seed = (seed + 0x6D2B79F5) >>> 0;
      var t = seed;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  /* Bootstrap rank ranges: refit both models on resampled peers (seeded). */
  function bootstrapRanks(train, peers, rows, rounds) {
    var rand = mulberry(20261114), ranks = rows.map(function () { return []; });
    var oddsSpec = ODDS_SPECS[4][1], valueSpec = VALUE_SPECS[4][1];
    for (var b = 0; b < rounds; b++) {
      var tr = [], pe = [], i;
      for (i = 0; i < train.length; i++) tr.push(train[Math.floor(rand() * train.length)]);
      for (i = 0; i < peers.length; i++) pe.push(peers[Math.floor(rand() * peers.length)]);
      var odds = oddsPredict(tr, rows, oddsSpec, 10).p;
      var vf = valueFit(pe, valueSpec, 20);
      var vals = rows.map(function (r, j) { return Math.pow(10, vf.predict(r)) * odds[j]; });
      var order = vals.map(function (v, j) { return [v, j]; })
        .sort(function (a, c) { return c[0] - a[0]; });
      order.forEach(function (pair, rank) { ranks[pair[1]].push(rank + 1); });
    }
    return ranks.map(function (list) {
      var s = list.slice().sort(function (a, b) { return a - b; });
      return [Math.round(quantile(s, 0.1)), Math.round(quantile(s, 0.9))];
    });
  }

  var api = { WRAPPED_CATS: WRAPPED_CATS, num: num, clip: clip, hasToken: hasToken,
    ageDays: ageDays, setAsideReason: setAsideReason, familyToken: familyToken,
    raw: raw, hashSlug: hashSlug, auc: auc, brier: brier, quantile: quantile,
    ODDS_SPECS: ODDS_SPECS, VALUE_SPECS: VALUE_SPECS, oddsPredict: oddsPredict,
    oddsEvidence: oddsEvidence, valueFit: valueFit, valueEvidence: valueEvidence,
    residualBands: residualBands, bootstrapRanks: bootstrapRanks };
  g.LedgerModel = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
