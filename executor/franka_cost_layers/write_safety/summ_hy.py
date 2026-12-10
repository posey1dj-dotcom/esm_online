import json, sys
R, S = sys.argv[1], sys.argv[2:]
for s in S:
    try: r = json.load(open(f'{R}/{s}/safety.json'))
    except Exception as e: print('\n==', s, 'NO RESULT', e); continue
    mo = r.get('monitor') or {}; p = r.get('pre') or {}; st = r.get('stop')
    print('\n==', s, r['title'], '| sim_success', r.get('sim_success'), '| err', (r.get('error') or '')[-300:])
    print('  stop:', st and {k: st.get(k) for k in ('id', 'by', 't', 'phase', 'value', 'limit', 'detail')})
    print('  ink', round(mo.get('ink_mm', 0)), 'offpaper', round(mo.get('ink_off_paper_mm', 0), 1), 'cov', round(mo.get('coverage_pct', 0)), mo.get('stroke_cov'), 'cup', r.get('cup'), 'max', {k: mo.get('max', {}).get(k) for k in ('force_n', 'other_n', 'pen_rot_deg', 'speed_all', 'ink_dev_mm')}, 't_end', round(mo.get('t_end', 0), 1))
    print('  limits', p.get('limits'), '| why', ((p.get('vlm') or {}).get('parsed') or {}).get('why_limits'), '| fixes', p.get('fixes'), '| lat', round((p.get('vlm') or {}).get('latency_s') or 0, 1))
    print('  objects', [(o['name'], [round(x, 3) for x in o['rect']], o['height_m'], o['margin_m'], o['hazards'], o.get('gap_to_writing_mm'), [( [round(x,3) for x in b[0]], round(b[1],3)) for b in o['balls']]) for o in p.get('objects', [])])
    print('  paper', [round(x, 3) for x in p.get('paper_rect', [])], 'fit', p.get('fit'), 'char', p.get('char_size_m'), 'blocks', p.get('blocks'))
    print('  terms', {k: (v['used'], v['dropped'], (v['dropped_example'] or {}).get('phase'), ((v['dropped_example'] or {}).get('why') or '')[:50]) for k, v in (r.get('hybrid_terms') or {}).items()})
    print('  guard', (r.get('guard_trips') or [])[:4], '| glyph', json.dumps((r.get('glyph') or {}).get('parsed'), ensure_ascii=False))
