// Race replay player (Dash clientside callbacks, wired up in main.py).
// The whole race arrives once in the replay_data store (see backend.get_replay);
// everything below runs in the browser, so playback needs no server round trips.

(function () {
    const PLAY = '▶ Play';
    const PAUSE = '❚❚ Pause';
    const MESSAGE_SECONDS = 12;   // how long a race-control message stays on screen
    const DIM = 0.2;              // opacity of drivers not picked in the filter bar
    let lastTick = null;          // wall-clock time of the previous tick (ms)

    function triggeredBy(prop) {
        const ctx = window.dash_clientside.callback_context;
        return ctx.triggered.some(t => t.prop_id === prop);
    }

    // Last item in a [t, ...]-sorted list with t <= now (binary search).
    function lastAtOrBefore(list, now, getT) {
        let lo = 0, hi = list.length - 1, hit = -1;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (getT(list[mid]) <= now) { hit = mid; lo = mid + 1; } else { hi = mid - 1; }
        }
        return hit;
    }

    // Car position at race time t, linearly interpolated between 2 Hz samples.
    function carAt(car, data, t) {
        const f = (t - data.t_start) / data.dt;
        const i = Math.floor(f);
        if (i < 0 || i >= car.x.length) return null;
        const x0 = car.x[i], y0 = car.y[i];
        if (x0 === null || y0 === null) return null;
        const x1 = car.x[i + 1], y1 = car.y[i + 1];
        if (x1 === null || x1 === undefined || y1 === null || y1 === undefined) return [x0, y0];
        const w = f - i;
        return [x0 + (x1 - x0) * w, y0 + (y1 - y0) * w];
    }

    function clock(t) {
        const sign = t < 0 ? '-' : '';
        let s = Math.floor(Math.abs(t));
        const h = Math.floor(s / 3600); s -= h * 3600;
        const m = Math.floor(s / 60); s -= m * 60;
        const pad = n => String(n).padStart(2, '0');
        return sign + (h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`);
    }

    // Running order at time t: each driver's latest position event.
    function orderAt(data, t) {
        const pos = {};
        for (const [et, num, p] of data.positions) {
            if (et > t) break;
            pos[num] = p;
        }
        return data.drivers
            .map(d => ({...d, pos: pos[d.number]}))
            .sort((a, b) => (a.pos ?? 99) - (b.pos ?? 99));
    }

    function emptyFigure(text) {
        return {
            data: [],
            layout: {
                xaxis: {visible: false}, yaxis: {visible: false},
                annotations: [{text: text, showarrow: false, font: {size: 16}}],
            },
        };
    }

    window.dash_clientside = Object.assign({}, window.dash_clientside, {
        replay: {
            togglePlay: function (nClicks, data, disabled) {
                // A new race (or no race) always starts paused.
                if (!data || triggeredBy('replay_data.data') || !triggeredBy('replay_play.n_clicks')) {
                    return [true, PLAY];
                }
                const playing = disabled;          // interval was off, so we start playing
                lastTick = null;
                return [!playing, playing ? PAUSE : PLAY];
            },

            advance: function (nIntervals, value, speed, max) {
                const nu = window.dash_clientside.no_update;
                const now = performance.now();
                // Use real elapsed time so the speed is right even if ticks arrive late.
                const elapsed = lastTick === null ? 0.1 : Math.min((now - lastTick) / 1000, 0.5);
                lastTick = now;
                if (value === null || value === undefined || value >= max) return nu;
                return Math.min(max, value + elapsed * (speed || 1));
            },

            render: function (t, data, picked) {
                if (!data) return emptyFigure('');
                if (t === null || t === undefined) t = data.t_start;
                const highlight = new Set(picked && picked.length ? picked : data.drivers.map(d => d.code));

                // Cars
                const xs = [], ys = [], colours = [], opacity = [], labels = [], hover = [];
                for (const d of data.drivers) {
                    const p = carAt(data.cars[String(d.number)], data, t);
                    if (!p) continue;
                    const on = highlight.has(d.code);
                    xs.push(p[0]); ys.push(p[1]);
                    colours.push(d.colour);
                    opacity.push(on ? 1 : DIM);
                    labels.push(on ? d.code : '');
                    hover.push(`${d.code} (${d.team})`);
                }

                // Leaderboard
                const order = orderAt(data, t);
                const tableFont = order.map(d => highlight.has(d.code) ? '#222' : '#aaa');
                const table = {
                    type: 'table',
                    domain: {x: [0.74, 1], y: [0, 0.86]},
                    columnwidth: [0.6, 0.35, 1.4, 2.2],
                    header: {
                        values: ['Pos', '', 'Driver', 'Team'],
                        fill: {color: '#2b2b2b'}, font: {color: 'white', size: 13},
                        align: 'left', height: 26,
                    },
                    cells: {
                        values: [
                            order.map(d => d.pos ?? '–'),
                            order.map(() => ''),
                            order.map(d => d.code),
                            order.map(d => d.team),
                        ],
                        fill: {color: ['white', order.map(d => d.colour), 'white', 'white']},
                        font: {color: [tableFont, tableFont, tableFont, tableFont], size: 13},
                        align: 'left', height: 24,
                    },
                };

                // Lap counter, clock, track status and race-control message
                const lapIdx = lastAtOrBefore(data.laps, t, l => l[0]);
                const lapText = lapIdx < 0 ? 'Grid' : `Lap ${data.laps[lapIdx][1]} / ${data.total_laps}`;
                const stIdx = lastAtOrBefore(data.status, t, s => s.t);
                const status = stIdx < 0 ? {label: 'GREEN FLAG', colour: '#2e9e44'} : data.status[stIdx];
                const msgIdx = lastAtOrBefore(data.messages, t, m => m[0]);
                const message = (msgIdx >= 0 && t - data.messages[msgIdx][0] <= MESSAGE_SECONDS)
                    ? data.messages[msgIdx][1] : '';

                const annotations = [
                    {text: `<b>${lapText}</b>`, x: 0, y: 1.06, xref: 'paper', yref: 'paper',
                     xanchor: 'left', showarrow: false, font: {size: 22}},
                    {text: `Race time ${clock(t)}`, x: 0, y: 1.0, xref: 'paper', yref: 'paper',
                     xanchor: 'left', showarrow: false, font: {size: 14, color: '#555'}},
                    {text: `<b>${status.label}</b>`, x: 0.36, y: 1.05, xref: 'paper', yref: 'paper',
                     showarrow: false, font: {size: 15, color: 'white'},
                     bgcolor: status.colour, borderpad: 6},
                    {text: '<b>Running order</b>', x: 0.74, y: 0.9, xref: 'paper', yref: 'paper',
                     xanchor: 'left', showarrow: false, font: {size: 15}},
                ];
                if (message) {
                    annotations.push({text: message, x: 0, y: -0.04, xref: 'paper', yref: 'paper',
                                      xanchor: 'left', showarrow: false,
                                      font: {size: 13, color: '#333'}, bgcolor: '#f2f2f2', borderpad: 5});
                }

                const track = data.track;
                return {
                    data: [
                        {type: 'scatter', mode: 'lines', x: track.x, y: track.y, hoverinfo: 'skip',
                         line: {color: '#c8c8c8', width: 12}, showlegend: false},
                        {type: 'scatter', mode: 'markers', x: track.x.slice(0, 1), y: track.y.slice(0, 1),
                         marker: {symbol: 'line-ns', size: 22, line: {width: 4, color: '#222'}},
                         hovertext: ['Start / finish'], hoverinfo: 'text', showlegend: false},
                        {type: 'scatter', mode: 'markers+text', x: xs, y: ys,
                         text: labels, textposition: 'top center', textfont: {size: 12},
                         hovertext: hover, hoverinfo: 'text', showlegend: false,
                         marker: {size: 15, color: colours, opacity: opacity,
                                  line: {width: 1.5, color: 'white'}}},
                        table,
                    ],
                    layout: {
                        uirevision: data.session_key,   // keep zoom/pan while the cars move
                        margin: {l: 10, r: 10, t: 70, b: 40},
                        xaxis: {visible: false, domain: [0, 0.7]},
                        yaxis: {visible: false, scaleanchor: 'x'},
                        plot_bgcolor: 'white', paper_bgcolor: 'white',
                        annotations: annotations,
                    },
                };
            },
        },
    });
})();
