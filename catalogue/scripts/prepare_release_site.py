"""Prepare the validated v3 archive for Pages in a separate checkout. No network writes."""
import csv
from html import escape
from pathlib import Path
import sys
from zipfile import ZipFile

from m31_pipeline.stage_04_catalogue import STEM, load_catalogue_config, stage_status


def prepare(out):
    root = Path(__file__).resolve().parents[1]
    config = load_catalogue_config(root/'config/stage_04_catalogue.json', project_root=root)
    if stage_status(config) != 'current':
        raise ValueError('Stage 04 release is missing or stale')
    if not (out/'.nojekyll').exists() or out.is_relative_to(root):
        raise ValueError('Use the separate M31 Pages checkout')
    with ZipFile(config.results_dir/'website.zip') as archive:
        for name in archive.namelist():
            dest = (out/name).resolve()
            if not dest.is_relative_to(out) or '.git' in Path(name).parts:
                raise ValueError(name)
            if name.endswith('/'):
                continue
            data = archive.read(name)
            if not dest.exists() or dest.read_bytes() != data:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)

    page = out/'index.html'
    html = page.read_text().replace('WORKING CATALOGUE', 'STAGE 04 · v3')
    guide = f'{STEM}_columns.md'
    block = ['<main><section><h2>Stage 04 · Catalogue downloads</h2>',
             '<p>Flux densities in µJy and peak brightnesses in µJy/beam. '
             'Join measurements by <code>entry</code> and detections by <code>parent</code>.</p>',
             '<table><tr><th>Table</th><th>Rows</th><th colspan="2">Download</th></tr>']
    for suffix, label in [('', 'Source catalogue'), ('_components', 'Gaussian components'),
                          ('_apertures', 'Aperture measurements'), ('_detections', 'Detection record')]:
        stem = STEM + suffix
        with (out/'release'/f'{stem}.csv').open() as stream:
            count = sum(1 for _ in csv.reader(stream)) - 1
        block.append(f'<tr><td>{label}</td><td>{count}</td>' + ''.join(
            f'<td><a download href="release/{stem}.{ext}" aria-label="{label} {ext.upper()}">{ext.upper()}</a></td>'
            for ext in ('fits', 'csv')) + '</tr>')
    block.append(f'</table><p><a href="release/columns.html">Read column descriptions</a> · '
                 f'<a download href="release/{guide}">Download Markdown</a> · '
                 '<a href="https://github.com/XFengwei/M31-Xband/tree/catalogue/catalogue">Pipeline and methods</a></p></section>')
    page.write_text(html[:html.index('</header>')+9] + '\n'.join(block) +
                    html.split('<main>', 1)[1].replace('Combined catalogue · 206 entries (µJy)', 'Photometry comparison · 206 entries (µJy)'))

    # Render the four generated Markdown tables using the site's own styles.
    text = (out/'release'/guide).read_text()
    head = html.split('<header>', 1)[0].replace('JVLA X-band radio sources', 'Stage 04 column descriptions')
    body = [head, '<header><a href="../">← Catalogue</a><h1>Stage 04 · Column descriptions</h1></header><main>',
            f'<a download href="{guide}">Download Markdown</a>']
    intro, *tables = text.split('\n## ')
    body.extend(f'<p>{escape(line)}</p>' for line in intro.splitlines()[1:] if line)
    for section in tables:
        title, *rows = section.strip().splitlines()
        body.append(f'<section><h2>{escape(title.capitalize())}</h2><div><table>')
        for row in rows:
            if not row.startswith('|') or row.startswith('|---'):
                continue
            tag = 'th' if row.startswith('| Column') else 'td'
            cells = [escape(s.strip().strip('`')) for s in row.strip('|').split('|')]
            body.append('<tr>' + ''.join(f'<{tag} style="text-align:left">{s}</{tag}>' for s in cells) + '</tr>')
        body.append('</table></div></section><br>')
    (out/'release/columns.html').write_text('\n'.join(body) + '</main></html>')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]).resolve())
