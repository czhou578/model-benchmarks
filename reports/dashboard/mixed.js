  // Charts for the mixed load step and the answer quality step.
  function hasNum(key, field) {
    return function (r) { return (r[key] || []).some(function (p) { return isNum(p[field]); }); };
  }
  function mixedLabel(x) { var p = String(x).split("x"); return fmtTokens(+p[0]) + " ×" + p[1]; }
  var SET_LABELS = { gsm8k: "GSM8K", extraction: "Schema extraction" };
  function setLabel(x) { return SET_LABELS[x] || x; }

  CHARTS.push({
    order: 31,
    id: "mixed_load", title: "Decode stream beside a long prefill",
    sub: "Token rate of a stream that already runs, while 1 or 4 long prompts arrive, as a share of its rate before. 100% is no slowdown.",
    when: function (runs) { return runs.some(hasNum("mixed_load", "rate_ratio")); },
    draw: function (plot, runs, width) {
      var rs = runs.filter(hasNum("mixed_load", "rate_ratio"));
      var xs = classUnion(rs, "mixed_load");
      var ok = gcol(plot, {
        width: width, aria: "Decode rate beside a long prefill", yFmt: fmtPct, yTick: fmtPct,
        groups: xs.map(function (x) {
          return {
            label: mixedLabel(x),
            bars: rs.map(function (r) {
              var q = function (field) { return at(r.mixed_load, x, field); };
              return { color: r.color, name: r.label, value: q("rate_ratio"), extra: [
                { value: fmtRate(q("rate_before")) + " to " + fmtRate(q("rate_during")), label: "stream rate, before and in the prefill window" },
                { value: fmtMs(q("max_gap_ms")), label: "longest gap of the stream" },
                { value: fmtMs(q("ttft_alone_ms")) + " to " + fmtMs(q("ttft_mixed_ms")), label: "TTFT of the long prompts, alone and beside the stream" },
              ] };
            }),
          };
        }),
      });
      return {
        ok: ok, legendKind: "rect", runs: rs,
        cols: ["Run"].concat(xs.map(function (x) { return mixedLabel(x) + " rate"; }), xs.map(function (x) { return mixedLabel(x) + " TTFT"; })),
        rows: rs.map(function (r) {
          return { run: r, cells: xs.map(function (x) { return fmtPct(at(r.mixed_load, x, "rate_ratio")); })
            .concat(xs.map(function (x) { return fmtTimes(at(r.mixed_load, x, "ttft_ratio")); })) };
        }),
      };
    },
  });
  CHARTS.push({
    order: 71,
    id: "quality", title: "Answer quality",
    sub: "Share of correct answers at the standard token cap: GSM8K math problems and JSON schema extraction.",
    when: function (runs) { return runs.some(hasNum("quality", "pass_rate")); },
    draw: function (plot, runs, width) {
      var rs = runs.filter(hasNum("quality", "pass_rate"));
      var xs = classUnion(rs, "quality");
      var count = function (r, x, a, b) { var p = at(r.quality, x, a), t = at(r.quality, x, b); return isNum(p) && isNum(t) ? fmt(p) + " of " + fmt(t) : "–"; };
      var ok = gcol(plot, {
        width: width, aria: "Answer quality by set", yFmt: fmtPct, yTick: fmtPct,
        groups: xs.map(function (x) {
          return {
            label: setLabel(x),
            bars: rs.map(function (r) {
              return { color: r.color, name: r.label, value: at(r.quality, x, "pass_rate"), extra: [
                { value: count(r, x, "passed", "total"), label: "answers passed" },
                { value: fmt(at(r.quality, x, "at_cap")), label: "answers cut at the token cap" },
                { value: count(r, x, "retry_passed", "retry_completed"), label: "retries passed, of the retries that finished" },
              ] };
            }),
          };
        }),
      });
      var cols = ["Run"];
      xs.forEach(function (x) { cols.push(setLabel(x), setLabel(x) + " cut", setLabel(x) + " retry"); });
      return {
        ok: ok, legendKind: "rect", runs: rs, cols: cols,
        rows: rs.map(function (r) {
          var cells = [];
          xs.forEach(function (x) { cells.push(count(r, x, "passed", "total"), fmt(at(r.quality, x, "at_cap")), count(r, x, "retry_passed", "retry_completed")); });
          return { run: r, cells: cells };
        }),
      };
    },
  });
