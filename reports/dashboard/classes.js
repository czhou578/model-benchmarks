  // Charts for the decode benchmark per prompt class and its spec comparison.
  var CLASS_LABELS = { prose: "Prose", code: "Code", json: "JSON", math: "Math", chat: "Chat" };
  function classLabel(x) { return CLASS_LABELS[x] || x; }
  // Classes in the order of the first run that has them. xUnion sorts numbers.
  function classUnion(runs, key) {
    var xs = [];
    runs.forEach(function (r) { r[key].forEach(function (p) { if (xs.indexOf(p.x) < 0) xs.push(p.x); }); });
    return xs;
  }
  function fmtRate(v) { return isNum(v) ? fmt(v, 1) + " tok/s" : "–"; }
  function fmtTimes(v) { return isNum(v) ? fmt(v, 2) + "×" : "–"; }
  function fmtRange(values, one) {
    var v = values.filter(isNum);
    return v.length ? one(Math.min.apply(null, v)) + " to " + one(Math.max.apply(null, v)) : "–";
  }

  CHARTS.push({
    order: 12,
    id: "decode_classes", title: "Decode speed by prompt class",
    sub: "Median tokens per second of the answer text for one request, for five kinds of output. A class with no bar gave no answer text in its token limit.",
    when: function (runs) { return withData(runs, "decode_classes").length > 0; },
    draw: function (plot, runs, width) {
      var rs = withData(runs, "decode_classes");
      var xs = classUnion(rs, "decode_classes");
      var ok = gcol(plot, {
        width: width, aria: "Decode speed by prompt class", yFmt: fmtRate,
        groups: xs.map(function (x) {
          return {
            label: classLabel(x),
            bars: rs.map(function (r) {
              var q = function (field) { return at(r.decode_classes, x, field); };
              return { color: r.color, name: r.label, value: q("median"), extra: [
                { value: fmtRange([q("min"), q("max")], function (v) { return fmt(v, 1); }), label: "lowest to highest request" },
                { value: fmt(q("n_success")) + " of " + fmt(q("n_requests")), label: "requests with a rate" },
                { value: fmtPct(q("reasoning_share")), label: "reasoning share of the output" },
                { value: isNum(q("tokens_per_event")) ? fmt(q("tokens_per_event"), 2) : "–", label: "tokens per stream event" },
                { value: fmtMs(q("event_gap_ms")), label: "gap between stream events" },
              ] };
            }),
          };
        }),
      });
      return {
        ok: ok, legendKind: "rect", runs: rs,
        cols: ["Run"].concat(xs.map(classLabel), ["Range"]),
        rows: rs.map(function (r) {
          var medians = xs.map(function (x) { return at(r.decode_classes, x, "median"); });
          return { run: r, cells: medians.map(function (v) { return fmt(v, 1); }).concat([fmtRange(medians, function (v) { return fmt(v, 1); })]) };
        }),
      };
    },
  });
  CHARTS.push({
    order: 61,
    id: "spec_classes", title: "MTP speed-up by prompt class",
    sub: "Decode speed with the MTP draft head on, divided by the speed with it off, from --compare-spec. 1× is no gain.",
    when: function (runs) { return withData(runs, "spec_classes").length > 0; },
    draw: function (plot, runs, width) {
      var rs = withData(runs, "spec_classes");
      var xs = classUnion(rs, "spec_classes");
      var ok = gcol(plot, {
        width: width, aria: "MTP speed-up by prompt class", yFmt: fmtTimes,
        yTick: function (v) { return fmt(v, v % 1 ? 1 : 0) + "×"; },
        groups: xs.map(function (x) {
          return {
            label: classLabel(x),
            bars: rs.map(function (r) {
              return { color: r.color, name: r.label, value: at(r.spec_classes, x, "speedup"), extra: [
                { value: fmtRate(at(r.spec_classes, x, "spec")), label: "MTP on" },
                { value: fmtRate(at(r.spec_classes, x, "baseline")), label: "MTP off" },
              ] };
            }),
          };
        }),
      });
      return {
        ok: ok, legendKind: "rect", runs: rs,
        cols: ["Run"].concat(xs.map(classLabel), ["Range"]),
        rows: rs.map(function (r) {
          var ratios = xs.map(function (x) { return at(r.spec_classes, x, "speedup"); });
          return { run: r, cells: ratios.map(fmtTimes).concat([fmtRange(ratios, fmtTimes)]) };
        }),
      };
    },
  });
