"""Fetch primary bibliographic records for refs.bib from Crossref. Output: verify/crossref_meta.json (+ fetch_meta.log via stdout).
Usage: cd paper/verify && python3 fetch_meta.py | tee fetch_meta.log   (needs internet).
2026-11-03 (天才): preprint look-ups removed under the project's citation rule (2026-10-22: published versions only);
the ReCoNet DOI was corrected to the ACCV 2018 chapter, and the Mamba-ST (WACV 2025) and EDSR (CVPRW 2017) DOIs added.
Entries without a DOI (ICLR 2022 / COLM 2024 / ICLR 2015 OpenReview or conference pages, NeurIPS / PMLR proceedings pages,
the DAVIS 2017 and Painter by Numbers data pages) are verified by hand; the page used is named in the refs.bib comment."""
import json,time,urllib.request
ua={'User-Agent':'Mozilla/5.0 (nndl-samam refs check; mailto:ouzihao@nicholasu.wecom.work)'}
dois={'samam':'10.1109/CVPR52734.2025.02651','styleid':'10.1109/CVPR52733.2024.00840','mambast':'10.1109/WACV61041.2025.00757',
 'mambair':'10.1007/978-3-031-72649-1_13','gatys2016':'10.1109/CVPR.2016.265','adain':'10.1109/ICCV.2017.167','sanet':'10.1109/CVPR.2019.00603',
 'adaattn':'10.1109/ICCV48922.2021.00658','stytr2':'10.1109/CVPR52688.2022.01104','adaconv':'10.1109/CVPR46437.2021.00788',
 'artflow':'10.1109/CVPR46437.2021.00092','cast':'10.1145/3528233.3530736','lpips':'10.1109/CVPR.2018.00068','artfid':'10.1007/978-3-031-16788-1_34',
 'ruder2016':'10.1007/978-3-319-45886-1_3','chen2017coherent':'10.1109/ICCV.2017.126','reconet':'10.1007/978-3-030-20876-9_40',
 'rerevst':'10.1109/TIP.2020.3024018','mccnet':'10.1609/aaai.v35i2.16208','raft':'10.1007/978-3-030-58536-5_24','coco':'10.1007/978-3-319-10602-1_48',
 'edsr':'10.1109/CVPRW.2017.151'}
def get(url):
  r=urllib.request.Request(url,headers=ua)
  with urllib.request.urlopen(r,timeout=40) as f: return f.read().decode('utf-8','replace')
cr={}
for k,d in dois.items():
  try:
    j=json.loads(get(f'https://api.crossref.org/works/{d}'))['message']
    cr[k]={'doi':d,'title':j.get('title'),'container':j.get('container-title'),'page':j.get('page'),'volume':j.get('volume'),'issue':j.get('issue'),
      'issued':j.get('issued',{}).get('date-parts'),'authors':[f"{a.get('given','')} {a.get('family','')}".strip() for a in j.get('author',[])],'publisher':j.get('publisher'),'event':j.get('event',{}).get('name') if isinstance(j.get('event'),dict) else None}
    print('CR',k,d,'|',(cr[k]['title'] or [''])[0][:60],'|',(cr[k]['container'] or [''])[0][:50],'|',cr[k]['page'],cr[k]['issued'],flush=True)
  except Exception as e:
    cr[k]={'doi':d,'error':str(e)}; print('CR',k,d,'ERROR',e,flush=True)
  time.sleep(1.0)
json.dump(cr,open('crossref_meta.json','w'),indent=1,ensure_ascii=False)
