"""kfetch.py — 翻页拉取 Kaggle kernel 输出中匹配正则的文件（kernels_output 只拉一页且不翻页）。"""
import os, re, time
def fetchMatching(api, ref, dest, pattern, pageSize=500, pause=2.0):
    """kernels_output 只拉一页（默认 20 个文件）且不翻页；这里按 page_token 翻完全部页（每页 pageSize，页间 pause 秒防 429），只下载匹配 pattern 的文件，保留相对路径。"""
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    owner, slug = ref.split('/')
    pat = re.compile(pattern)
    got, tok, pages = [], None, 0
    while True:
        with api.build_kaggle_client() as kc:
            rq = ApiListKernelSessionOutputRequest()
            rq.user_name, rq.kernel_slug, rq.page_size, rq.page_token = owner, slug, pageSize, tok or ''
            rs = kc.kernels.kernels_api_client.list_kernel_session_output(rq)
        pages += 1
        for it in rs.files or []:
            name = str(it.file_name or '')
            if not pat.search(name):
                continue
            out = os.path.join(dest, os.path.normpath(name))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            r = requests.get(str(it.url), stream=True, timeout=180)
            r.raise_for_status()
            with open(out, 'wb') as f:
                for ch in r.iter_content(1 << 16):
                    f.write(ch)
            got.append(name)
        if pages == 1 and getattr(rs, 'log', None):
            with open(os.path.join(dest, '_session.log'), 'w') as f:
                f.write(str(rs.log)[:2 * 1048576])
        tok = rs.next_page_token
        if not tok:
            break
        time.sleep(pause)
    return got, pages
