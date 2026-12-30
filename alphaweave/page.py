"""One self-contained web page per stock: what to follow, a map of the supply web, what changed, and the proof for every link."""

import json
from datetime import date

from weave import best, current, rank

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light;--bg:#f7f7f5;--card:#fff;--ink:#191919;--soft:#5f5f5f;--line:#e2e2de;--named:#257de0;--hidden:#f47230;--wash:#eef4fc}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--bg:#121212;--card:#191919;--ink:#efefef;--soft:#a3a3a3;--line:#303030;--named:#338ced;--hidden:#e76624;--wash:#1b2633}}
:root[data-theme=dark]{color-scheme:dark;--bg:#121212;--card:#191919;--ink:#efefef;--soft:#a3a3a3;--line:#303030;--named:#338ced;--hidden:#e76624;--wash:#1b2633}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:40px 20px 80px}h1{font-size:34px;line-height:1.15;margin:0 0 8px;letter-spacing:-.02em}h2{font-size:20px;margin:44px 0 12px}
p{margin:0 0 12px;max-width:70ch}.soft{color:var(--soft)}.card{background:var(--card);border:1px solid var(--line);border-radius:12px}
ol.follow{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
ol.follow button{display:flex;flex-direction:column;align-items:flex-start;justify-content:flex-start;width:100%;height:100%;text-align:left;padding:14px 16px;font:inherit;color:inherit;cursor:pointer}
ol.follow button:hover,ol.follow button:focus-visible{border-color:var(--named);outline:none}
.name{font-weight:650}.tick{color:var(--soft);font-size:14px;margin-left:6px}.why{color:var(--soft);font-size:15px;margin-top:2px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;background:var(--named)}.dot.h{background:var(--hidden)}
.alert{margin-top:6px;font-size:15px}.legend{display:flex;gap:20px;flex-wrap:wrap;margin:0 0 10px;font-size:15px}
.scroll{overflow-x:auto}svg{display:block}svg text{fill:var(--ink);font-size:14px;paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round}svg text.s{fill:var(--soft);font-size:12.5px}
.link{fill:none;stroke:var(--line);stroke-width:1.5}.link.on{stroke:var(--named);stroke-width:2}.link.on.h{stroke:var(--hidden)}
.node{cursor:pointer}.node circle{fill:var(--named);stroke:var(--card);stroke-width:2}.node.h circle{fill:var(--hidden)}.node.seed circle{fill:var(--ink)}
.node:focus{outline:none}.node:focus-visible circle{stroke:var(--ink);stroke-width:2.5}.dim{opacity:.28}
#proof{position:sticky;bottom:12px;margin-top:16px;padding:16px 18px;box-shadow:0 6px 24px rgba(0,0,0,.12);display:none;max-height:46vh;overflow:auto}
#proof h3{margin:0 0 6px;font-size:17px}#proof blockquote{margin:10px 0 2px;padding-left:12px;border-left:3px solid var(--line)}#proof .x{float:right;border:0;background:none;color:var(--soft);font:inherit;cursor:pointer}
a{color:var(--named)}table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;padding:8px 12px;border-top:1px solid var(--line);vertical-align:top}th{color:var(--soft);font-weight:500;border-top:0}
input{font:inherit;padding:8px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);width:min(360px,100%);margin-bottom:12px}
ul.plain{margin:0;padding:0;list-style:none}ul.plain li{padding:3px 0}
</style></head><body><main>
<h1 id="h"></h1><p class="soft" id="sub"></p>
<h2>Follow these first</h2><ol class="follow" id="follow"></ol>
<h2>The supply web</h2>
<div class="legend"><span><span class="dot"></span><span id="l1"></span></span><span><span class="dot h"></span><span id="l2"></span></span></div>
<div class="card scroll"><svg id="map" role="img"></svg></div>
<div id="proof" class="card" role="region" aria-live="polite"></div>
<div id="changes"></div>
<h2>Every link and its proof</h2><input id="q" type="search" placeholder="Search a company or a part" aria-label="Search a company or a part">
<div class="card scroll"><table><thead><tr><th>Supplier</th><th>Supplies</th><th>With</th><th>Sentence in the filing</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="soft" style="margin-top:28px">Made with AlphaWeave on __DATE__. A language model read the filings, so a link can be wrong: check its sentence. This is research, not investment advice.</p>
</main><script>
const D=__DATA__;const $=i=>document.getElementById(i),esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const nm=D.name,N=D.follow,by=Object.fromEntries(N.map(n=>[n.id,n]));
$("h").textContent=`What ${nm} is built from`;$("sub").textContent=`Read from ${D.filings} annual reports filed with the SEC. Pick any company to see the sentence that proves the link.`;
$("l1").textContent=`Direct supplier of ${nm}`;$("l2").textContent=`Hidden: supplies its suppliers`;
const list=a=>a.length<2?a.join(""):a.slice(0,-1).join(", ")+" and "+a[a.length-1];
function why(n){const w=[];if(n.named)w.push(n.what?`Supplies ${n.what}`:"Direct supplier"+(n.industry?` (${n.industry})`:""));if(n.sole)w.push("text mentions a sole or limited source");
 if(n.behind.length)w.push(`stands behind ${n.behind.length} of its suppliers (${list(n.behindNames.slice(0,3))}${n.behind.length>3?", …":""})`);return w.join("; ").replace(/^./,c=>c.toUpperCase())}
$("follow").innerHTML=N.slice(0,9).map(n=>`<li><button class="card" data-id="${esc(n.id)}"><span><span class="dot ${n.named?"":"h"}"></span><span class="name">${esc(n.name)}</span><span class="tick">${esc(n.symbol)}</span></span><div class="why">${esc(why(n))}</div>${n.alert?`<div class="alert">⚠ ${esc(n.alert)}</div>`:""}</button></li>`).join("");
// map: hidden suppliers on the left, direct ones in the middle, the stock on the right
const direct=N.filter(n=>n.named).slice(0,18),shown=new Set(direct.map(n=>n.id)),hidden=N.filter(n=>!n.named&&n.behind.some(b=>shown.has(b))).slice(0,14);
const gap=46,H=Math.max(direct.length,hidden.length,3)*gap+40,W=1060,X=[250,620,960],y=(i,n)=>H/2+(i-(n-1)/2)*gap,P={};
hidden.forEach((n,i)=>P[n.id]=[X[0],y(i,hidden.length)]);direct.forEach((n,i)=>P[n.id]=[X[1],y(i,direct.length)]);P.__=[X[2],H/2];
const curve=(a,b)=>`M${a[0]+7},${a[1]}C${(a[0]+b[0])/2},${a[1]} ${(a[0]+b[0])/2},${b[1]} ${b[0]-7},${b[1]}`;let g="";
hidden.forEach(n=>n.behind.filter(b=>shown.has(b)).forEach(b=>g+=`<path class="link h" data-a="${esc(n.id)}" data-b="${esc(b)}" d="${curve(P[n.id],P[b])}"/>`));
direct.forEach(n=>{g+=`<path class="link" data-a="${esc(n.id)}" data-b="__" d="${curve(P[n.id],P.__)}"/>`;n.behind.filter(b=>shown.has(b)).forEach(b=>{const p=P[n.id],q=P[b];g+=`<path class="link" data-a="${esc(n.id)}" data-b="${esc(b)}" d="M${p[0]-7},${p[1]}C${p[0]-70},${p[1]} ${q[0]-70},${q[1]} ${q[0]-7},${q[1]}"/>`})});
const cut=(s,n)=>s.length>n?s.slice(0,n-1)+"…":s;
const node=(n,cls,side)=>{const[p,q]=P[n.id];return `<g class="node ${cls}" tabindex="0" role="button" aria-label="${esc(n.name)}" data-id="${esc(n.id)}"><rect x="${side<0?p-240:p-12}" y="${q-20}" width="252" height="40" fill="transparent"/><circle cx="${p}" cy="${q}" r="7"/><text x="${p+side*14}" y="${n.what&&n.named?q-1:q+5}" text-anchor="${side<0?"end":"start"}">${esc(cut(n.name,30))}</text>${n.what&&n.named?`<text class="s" x="${p+side*14}" y="${q+14}">${esc(cut(n.what,36))}</text>`:""}</g>`};
g+=hidden.map(n=>node(n,"h",-1)).join("")+direct.map(n=>node(n,"",1)).join("")+`<g class="node seed"><circle cx="${X[2]}" cy="${H/2}" r="9"/><text x="${X[2]}" y="${H/2+28}" text-anchor="middle" font-weight="650">${esc(nm)}</text></g>`;
const svg=$("map");svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.setAttribute("width",W);svg.setAttribute("height",H);svg.setAttribute("aria-label",`${direct.length} direct suppliers of ${nm} and ${hidden.length} hidden ones behind them`);svg.innerHTML=g;
function light(id){const near=new Set([id]);svg.querySelectorAll(".link").forEach(l=>{const on=l.dataset.a===id||l.dataset.b===id;l.classList.toggle("on",on);if(on){near.add(l.dataset.a);near.add(l.dataset.b)}});svg.querySelectorAll(".node[data-id]").forEach(n=>n.classList.toggle("dim",!near.has(n.dataset.id)))}
function clear(){svg.querySelectorAll(".on").forEach(e=>e.classList.remove("on"));svg.querySelectorAll(".dim").forEach(e=>e.classList.remove("dim"))}
function show(id){const n=by[id];if(!n)return;const E=D.links.filter(e=>e.s===id&&(e.c===D.id||n.behind.includes(e.c)));light(id);
 $("proof").innerHTML=`<button class="x" aria-label="Close">Close</button><h3>${esc(n.name)}</h3><div class="soft">${esc(why(n))}</div>`+E.map(e=>`<blockquote>${esc(e.text)}</blockquote><div class="soft">${esc(e.filer)}'s annual report, filed ${esc(e.filed)}. <a href="${esc(e.url)}" target="_blank" rel="noopener">Open the filing</a></div>`).join("");
 $("proof").style.display="block";$("proof").querySelector(".x").onclick=()=>{$("proof").style.display="none";clear()}}
document.addEventListener("click",e=>{const t=e.target.closest("[data-id]");if(t)show(t.dataset.id)});svg.addEventListener("keydown",e=>{const t=e.target.closest("[data-id]");if(t&&(e.key==="Enter"||e.key===" ")){e.preventDefault();show(t.dataset.id)}});
svg.addEventListener("mouseover",e=>{const t=e.target.closest(".node[data-id]");if(t&&$("proof").style.display!=="block")light(t.dataset.id)});svg.addEventListener("mouseout",()=>{if($("proof").style.display!=="block")clear()});
const li=e=>`<li><b>${esc(e.sn)}</b>${e.what?" · "+esc(e.what):""}</li>`;
if(D.fresh.length||D.gone.length)$("changes").innerHTML=`<h2>What changed since last year's report</h2>`+(D.fresh.length?`<p class="soft">Named for the first time</p><ul class="plain">${D.fresh.map(li).join("")}</ul>`:"")+(D.gone.length?`<p class="soft" style="margin-top:14px">No longer named anywhere in the report</p><ul class="plain">${D.gone.map(li).join("")}</ul>`:"");
const rows=q=>$("rows").innerHTML=D.links.filter(e=>!q||(e.sn+e.cn+e.what).toLowerCase().includes(q)).slice(0,400).map(e=>`<tr><td>${esc(e.sn)}</td><td>${esc(e.cn)}</td><td>${esc(e.what)}</td><td>${esc(cut(e.text,320))} <a href="${esc(e.url)}" target="_blank" rel="noopener">Filing</a></td></tr>`).join("");
rows("");$("q").addEventListener("input",e=>rows(e.target.value.trim().toLowerCase()));
</script></body></html>
"""


def write_page(edges, seed, name, symbols, fresh=(), gone=(), alerts=None, path=None):
    E, R = best(current(edges)), rank(edges, seed)
    shown = {e["supplier"]: e["supplier_name"] for e in E}
    slim = lambda e: dict(
        s=e["supplier"],
        c=e["customer"],
        sn=e["supplier_name"],
        cn=e["customer_name"],
        what=e["what"],
        text=e["sentence"],
        url=e["url"],
        filed=e["filed"],
        filer=e["supplier_name"] if e["filer"] == e["supplier"] else e["customer_name"],
        p=e["p"],
    )
    follow = [
        dict(
            id=r["id"],
            name=r["name"],
            symbol=symbols.get(r["id"], ("", ""))[1],
            named=r["named"],
            sole=r["sole"],
            what=r["what"],
            industry=r["industry"],
            behind=r["behind"],
            behindNames=[shown.get(b, b) for b in r["behind"]],
            alert=(alerts or {}).get(r["id"], ""),
        )
        for r in R
    ]
    order = {r["id"]: i for i, r in enumerate(R)}
    data = dict(
        id=seed,
        name=name,
        filings=len({e["accession"] for e in edges}),
        follow=follow,
        fresh=[slim(e) for e in fresh],
        gone=[slim(e) for e in gone],
        links=[
            slim(e)
            for e in sorted(
                E,
                key=lambda e: (
                    e["customer"] != seed,
                    order.get(e["supplier"], 9999),
                    e["supplier_name"],
                ),
            )
        ],
    )
    html = (
        PAGE.replace(
            "__TITLE__", f"What {name} is built from".replace("&", "&amp;").replace("<", "&lt;")
        )
        .replace("__DATE__", date.today().strftime("%B %d, %Y").replace(" 0", " "))
        .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )
    path = path or f"{seed}.html"
    open(path, "w", encoding="utf-8").write(html)
    return path
