"""Refresh the v3 parent sample and review page from saved 5/3 detection products."""
from base64 import b64encode
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from m31_pipeline import stage_01_detection as st, stage_01_gallery as gallery
from m31_pipeline import stage_02_photometry as phot

ROOT = Path(__file__).resolve().parents[1]


def main():
    started = datetime.now(timezone.utc).isoformat()
    settings = phot.load_photometry_config(ROOT/'config/stage_02_photometry.json', project_root=ROOT)
    config = settings.base
    rule = config.catalog_selection
    layout = st.StagePaths.from_root(config.results_dir, create=False)
    paths = st.catalog_paths(layout, config)
    saved = json.loads((layout.metadata/'provenance.json').read_text())['configuration_and_inputs']
    now = json.loads(json.dumps(st.stage_payload(config)))
    if (saved['inputs'] != now['inputs'] or saved['code']['pybdsf_tools'] != now['code']['pybdsf_tools']
            or any(saved['settings'][k] != now['settings'][k] for k in ('source_detection','inputs'))
            or config.image_version != 'v3' or (rule.min_primary_beam, rule.peak_snr_min) != (.15,4.75)
            or (config.source_detection.thresh_pix,config.source_detection.thresh_isl) != (5,3)):
        raise ValueError('Check v3 delivery, selection and saved PyBDSF provenance before refreshing')
    srl, gaul = [Table.read(paths[k]) for k in ('srl_fits','gaul_fits')]
    cat = st.build_catalogue(config, srl, gaul)
    field = gallery.Field(config, layout, srl, gaul, cat)
    pb = fits.getdata(st.input_paths(config)['full_primary_beam']).squeeze()
    index = gallery.detection_table(config, srl, gaul, cat, pb, field.wcs)
    matches = {int(cat['Source_id'][k]):(o,state) for o,k,state in phot.match_overrides(cat, settings) if k is not None}
    audit = index[['Source_id','Name','RA','DEC','pb_response','snr_scaled','reason','n_gaussians']]
    plans, groups, entries = [], [], []
    for row in index:
        i = int(row['Source_id'])
        o,state = matches.get(i,(None,''))
        n = int(row['n_gaussians'])
        if row['reason'] == 'extended only':
            plan, group, count = 'One extended region','out',0
        elif row['status'] != 'accepted':
            plan, group, count = 'Outside compact sample','out',0
        elif o and o.combine_components:
            plan, group, count = 'Combined flux · one entry','combined',1
        elif o and o.components:
            count = len(o.components)
            plan,group = f'Reviewed positions · {count} '+('entries' if count>1 else 'entry'), 'split' if count>1 else 'single'
        elif o and o.fixed_beam_peak:
            plan,group,count = 'Fixed F2 beam at peak · one entry','single',1
        elif o and o.single_component:
            plan,group,count = 'Single Gaussian','single',1
        elif n > 1:
            plan,group,count = f'{n} Gaussian starts · {n} entries','split',n
        else:
            plan,group,count = 'One entry','single',1
        if state=='carried over':
            plan += ' · v2 instruction'
            group = 'legacy'
        plans.append(plan)
        groups.append(group)
        entries.append(count)
    audit['fit_plan'],audit['planned_entries'] = plans,entries
    reasons,counts = np.unique(index['reason'],return_counts=True)
    print(dict(zip(reasons,counts)),sum(entries),flush=True)
    assert dict(zip(reasons,counts)) == {'compact':177,'extended only':7,'PB':1,'S/N':23,'PB and S/N':77}
    assert set(audit['Source_id'][audit['planned_entries']>0]) == set(cat['Source_id'])
    folder = layout.figures/'cutouts'
    cards = []
    for row,plan,group in zip(index,plans,groups):
        i = int(row['Source_id'])
        sn, pbval = row['snr_scaled'],row['pb_response']
        reason = str(row['reason'])
        label,tag = {'compact':('Compact parent','compact'),'extended only':('Extended only','extended'),
                     'S/N':('Below S/N cut','sn'),'PB':('Below PB limit','pb'),
                     'PB and S/N':('Below both cuts','both')}[reason]
        tags = [tag,group]
        if tag=='compact' and sn<=5:
            tags.append('near')
        if tag=='compact' and row['n_gaussians']>1:
            tags.append('multi')
        if tag in ('pb','sn','both'):
            tags.append('excluded')
        name = escape(str(row['Name']).split(' ',1)[-1])
        buf = BytesIO()
        gallery.plot_panel(field,row,rule.peak_snr_min,buf,review_status=f'{label}   PB-scaled S/N {sn:.3f}')
        image = b64encode(buf.getvalue()).decode()
        cards.append(f"""<article id="src{i}" data-id="{i}" data-name="{name}" data-tags="{' '.join(tags)}" data-sn="{sn}" data-pb="{pbval}">
<header><b>ID {i}</b><span class="{tag}">{label}</span></header>
<div>{name} · {plan}</div><strong>S/N {sn:.3f} &nbsp; PB {pbval:.3f}</strong>
<img loading="lazy" alt="F2 Gaussian fits for ID {i}" src="data:image/png;base64,{image}"></article>""")
    template = Path(__file__).with_name('selection_review.html').read_text()
    html = template.replace('<!--cards-->', ''.join(cards)).replace('PLANNED',str(sum(entries)))
    cat.write(paths['catalogue_fits'],overwrite=True)
    cat.write(paths['catalogue_csv'],overwrite=True)
    audit.write(layout.catalogs/'selection_review.csv',overwrite=True)
    (folder/'selection_review.html').write_text(html)
    payload = st.selection_payload(config,layout)
    st.write_provenance(layout.metadata/'selection_provenance.json', stage='selection_from_saved_detections',
                        payload=payload, signature=st.signature_of(payload), relative_to=ROOT, started_utc=started,
                        outputs=[paths['catalogue_csv'], paths['catalogue_fits'],layout.catalogs/'selection_review.csv',folder/'selection_review.html'])


if __name__=='__main__':
    main()
