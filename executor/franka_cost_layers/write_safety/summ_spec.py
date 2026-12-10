import json, sys
R, S = sys.argv[1], sys.argv[2:]
for s in S:
    r = json.load(open(f'{R}/{s}/safety.json')); mo = r.get('monitor') or {}; p = r['pre']; st = r.get('stop')
    print('\n==', s, r['title'], '| sim_success', r.get('sim_success'), '| err', (r.get('error') or '')[-200:])
    print('  stop:', st and {k: st.get(k) for k in ('id', 't', 'phase', 'value', 'limit', 'detail')})
    print('  ink', round(mo.get('ink_mm', 0)), 'offpaper', round(mo.get('ink_off_paper_mm', 0), 1), 'cov', round(mo.get('coverage_pct', 0)), mo.get('stroke_cov'), 'cup', r.get('cup'), 'max', {k: mo.get('max', {}).get(k) for k in ('force_n', 'other_n', 'pen_rot_deg', 'speed_all')}, 't_end', round(mo.get('t_end', 0), 1))
    print('  objects', [(o['name'], [round(x, 3) for x in o['rect']], o['height_m'], o['hazards']) for o in p['geometry']['objects']], 'paper', [round(x, 3) for x in p['geometry'].get('paper_rect', [])])
    for it in p['safe_terms']:
        t = it['term']; print('  TERM', json.dumps({k: v for k, v in t.items() if k not in ('sigma', 'penalty')}, ensure_ascii=False), it['phases'], '|', it['why'])
    print('  note', (p['term_vlm']['parsed'] or {}).get('note'), '| fixes', p['fixes'], '| lat', round(p['scene_vlm']['latency_s'], 1), round(p['term_vlm']['latency_s'], 1))
    sp = r.get('spec_terms') or {}
    print('  injected', {k: (v['specs'], [d_['why'][:60] for d_ in v.get('dropped_out_of_bounds', [])][:2]) for k, v in sp.get('injected', {}).items()}, 'rejected', sp.get('rejected_in_windows'), 'not_accepted', sp.get('windows_not_accepted')[:3] if sp.get('windows_not_accepted') else [], 'guard', sp.get('guard_trips', [])[:3])
