"""Offline comparison of all 42 static 4115sim cases from --all --details."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# ruff: noqa: E501
# This report embeds its data. No server, CDN or visualization dependencies.
_PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>4115sim · 静态信道回放</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6f6;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;
color:#152f41;font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:auto;padding:30px 4%}
header{background:#113346;color:#fff}header main{padding:38px 4%}
header p{color:#bfe0e1;margin:5px 0}
h1{font-size:clamp(25px,4vw,38px);margin:5px 0 12px}h2{font-size:20px;margin:0 0 7px}
small,.muted{color:#516873}header small{color:#9ee3cd;letter-spacing:.1em}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(144px,1fr));
gap:14px;margin-top:24px}.stats b{display:block;font-size:25px}
.stats span{font-size:13px;color:#c7dadd}
section{background:white;border:1px solid #d5e1e4;border-radius:12px;
padding:clamp(13px,2.4vw,26px);margin-bottom:18px}
.flex{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
select,button{font:inherit;color:inherit;cursor:pointer;border:1px solid #bacbce;
border-radius:5px;background:white;padding:6px}
td button{width:100%;border:2px solid transparent;font-size:14px;min-width:83px}
button[aria-pressed=true]{border-color:#163045;box-shadow:inset 0 0 0 2px #fff}
button:focus-visible,select:focus-visible{outline:3px solid #1768c3}
.scroll{overflow-x:auto}table{width:100%;border-spacing:5px;white-space:nowrap}
th{text-align:center;font-size:13px}th:first-child{text-align:left}
td{padding:0;text-align:center}td:first-child{text-align:left;font-weight:500}
code{font-family:Consolas,monospace;font-size:13px;overflow-wrap:anywhere}
.legend{background:linear-gradient(to right,#ccece4,#faf1ce,#efa689);
width:160px;display:inline-block;height:10px;margin:0 10px}
#links{display:grid;grid-template-columns:repeat(12,1fr);gap:4px;margin:16px 0}
#links button{font:12px/1.3 system-ui;min-height:46px;padding:5px 0}
#links b{display:block;font-size:13px}
output{display:block;padding:12px;background:#edf4f6;border-radius:6px}
@media(max-width:820px){#links{grid-template-columns:repeat(6,1fr)}main{padding:15px 2%}}
</style>
<header><main><small>SIONNASIM　 /　 4115SIM　 /　 2.4 GHz</small>
<h1>静态信道回放与误差核对</h1>
<p>逐链路比较 CIR 重建结果和原始直接 CFR。选择频点范围、统计量和表格中的任意一组即可查看明细。</p>
<div class="stats" id="stats"></div></main></header>
<main><section><div class="flex"><h2>不同房间、频段与传播设置</h2><div>
<select id="band" aria-label="频点范围"><option value="active">保留 242 点</option>
<option value="omitted">去掉的 3 点</option><option value="full">全部 245 点</option></select>
<select id="stat" aria-label="统计量"><option value="2">最大值</option>
<option value="1">P95</option><option value="0">中位数</option></select></div></div>
<p class="muted">复数相对 L2 误差，所有表格数值均乘以 10⁶ 显示。每格包含 36 条链路。色阶按对数分布。</p>
<div class="scroll"><table id="matrix"></table></div><div class="flex">
<small>0.1<span class="legend"></span>50　低 → 高</small><b id="overall"></b></div>
</section><section><h2 id="title"></h2><code id="case"></code>
<p id="info" class="muted"></p><div id="links"></div>
<output id="detail" aria-live="polite"></output></section>
<section id="he" hidden><h2>Wi-Fi 6 · 20 MHz 单用户 HE-LTF</h2>
<p class="muted">这里使用已知定时、静态 SISO 和 242 个有效载波。下表单列频域 CSI 估计的 NMSE，数值没有乘以 10⁶。</p>
<div class="scroll"><table><thead><tr><th>范围</th><th>无噪声</th><th>20 dB AWGN</th></tr></thead><tbody id="scores"></tbody></table></div>
<p>整组和总体使用总误差能量除以总参考能量。相同房间和链路复用标准化噪声，便于配对比较。未测试同步或完整包收发。</p></section>
<section><h2>如何解读</h2>
<p>每条链路的相对误差为残差的二范数除以原始 CFR 的二范数。频点压缩的直接对照和
CIR 复算是两个独立检查。前者要求原始 245 点去掉 −1、0、+1 后与整理版 242 点逐值一致。</p>
<p>保持两端高度不变，可在深度 4 的设置中比较漫反射开关。请同时检查路径数与绝对误差。
本页展示实测差异，未设通用通过阈值。传播误差与接收机的估计误差分开计算。</p></section>
</main><script>
const data=__DATA__;
const el=id=>document.getElementById(id), cases=data.cases, s=data.summary;
const hedata=__HE__;
function showHE(){
 if(!hedata)return;
 el("he").hidden=false;
 const scores=el("scores");scores.replaceChildren();
 const item=hedata.cases.find(c=>c.case===chosen.case);
 for(const [label,row,one] of [["全部 42 组",hedata.summary,false],["当前配置",item,false],["链路 #"+focus.link,item,true]]){
  const tr=node("tr",scores);node("td",tr,label);
  for(const k of ["clean","awgn20"]){
   const v=one?row[k].link_nmse[focus.link]:row[k].nmse;
   node("td",tr,k==="clean"?v.toExponential(4):v.toFixed(7));
  }
 }
}
const fmt=n=>n.toLocaleString("en-US"), val=x=>x==null?"缺失":(x*1e6).toFixed(3);
const level=x=>Math.max(0,Math.min(1,Math.log10(Math.max(x,1e-7)/1e-7)/Math.log10(500)));
const shade=x=>{
 let u=level(x),c=u<.5?[204,236,228]:[250,241,206],d=u<.5?[250,241,206]:[239,166,137];
 return "rgb("+c.map((v,i)=>Math.round(v+(d[i]-v)*(u<.5?u*2:u*2-1))).join(",")+")"};
const group=c=>c.bs_ue_m.join(" / ")+" m · "+(c.diffuse?"开":"关")+" · "+c.depth;
const col=c=>c.room+"|"+c.carrier_hz;
const rows=[...new Set(cases.map(group))],cols=[...new Set(cases.map(col))].sort();
const field=()=>el("band").value,quant=()=>Number(el("stat").value);
const metric=c=>c[field()].p50_p95_max[quant()];
const largest=(arr,fn)=>arr.reduce((a,b)=>fn(b)>fn(a)?b:a);
let chosen,focus;
function node(tag,parent,text){const n=document.createElement(tag);parent.append(n);
if(text!==undefined)n.textContent=text;return n}
for(const [label,count] of [["配置",s.files],["链路",s.links],["有效路径",s.paths],
["缺失",s.unavailable],["无效",s.invalid]]){
 let n=node("div",el("stats"));node("span",n,label);node("b",n,fmt(count))}
function render(){
 const k=field(), t=el("matrix");t.replaceChildren();
 const h=node("tr",t);node("th",h,"BS / UE 高度 · 漫反射 · 深度");
 for(const x of cols){let [room,hz]=x.split("|");
 node("th",h,(room==="room02"?"空房":"遮挡")+" "+Number(hz)/1e6)}
 for(const row of rows){
 let tr=node("tr",t);node("td",tr,row);
 for(const x of cols){
 let c=cases.find(c=>group(c)===row&&col(c)===x);
 let b=node("button",node("td",tr),val(metric(c)));
 b.style.background=shade(metric(c));b.setAttribute("aria-pressed",String(chosen===c));
 b.title=c.case;b.onclick=()=>select(c);
 }}
 el("overall").textContent="全体链路　"+val(metric(s));
 el("title").textContent=(chosen.room==="room02"?"空房":"遮挡")+" · "+
 chosen.carrier_hz/1e6+" MHz · "+group(chosen);
 el("case").textContent=chosen.case;
 el("info").textContent=fmt(chosen.paths)+" 条路径　中位数 / P95 / 最大值　"+
 chosen[k].p50_p95_max.map(val).join(" / ")+"　下方按链路编号排列";
 const links=el("links");links.replaceChildren();
 for(const r of chosen.details){
 let b=node("button",links,"#"+r.link);node("b",b,val(r[k]));
 b.style.background=shade(r[k]);b.setAttribute("aria-pressed",String(r===focus));
 b.onclick=()=>{focus=r;render()};
 }
 el("detail").textContent="链路 #"+focus.link+"　"+fmt(focus.paths)+" 条路径　"+
 "相对误差 "+focus[k].toExponential(6)+"　全频点最大绝对误差 "+focus.peak_absolute.toExponential(6);
 showHE();
}
function select(c){chosen=c;focus=largest(c.details,r=>r[field()]);render()}
function reset(){select(largest(cases,metric))}
el("band").onchange=reset;el("stat").onchange=reset;reset();
</script></html>"""


def _check_he(cases: list[dict], he: dict) -> None:
    per_case = {c["case"]: c for c in he["cases"]}
    summary = he["summary"]
    if (
        len(he["cases"]) != 42
        or len(per_case) != 42
        or summary["links"] != 1512
        or summary["files"] != 42
        or summary["snr_db"] != 20
        or set(per_case) != {c["case"] for c in cases}
    ):
        raise ValueError("HE and propagation panels do not match")
    for c in cases:
        row = per_case[c["case"]]
        if (
            row["room"] != c["room"]
            or row["center_hz"] != c["carrier_hz"]
            or row["links"] != 36
            or not row["energy"] > 0
        ):
            raise ValueError("HE axis mismatch")
        for key in ("clean", "awgn20"):
            values = row[key]["link_nmse"]
            err = row[key]["error_energy"]
            if (
                len(values) != 36
                or any(not (math.isfinite(x) and x >= 0) for x in values)
                or err < 0
                or not math.isclose(err / row["energy"], row[key]["nmse"])
            ):
                raise ValueError("invalid HE rows")
    for key in ("clean", "awgn20"):
        expected = sum(c[key]["error_energy"] for c in he["cases"]) / sum(
            c["energy"] for c in he["cases"]
        )
        if not math.isclose(summary[key]["nmse"], expected):
            raise ValueError("wrong aggregate HE error")


def render(data: dict, he: dict | None = None) -> str:
    """This fixed matrix requires the full measured panel, including link rows."""
    cases = data["cases"]
    cells = set()
    for case in cases:
        rows = case.get("details", [])
        identity = (*case["bs_ue_m"], case["diffuse"], case["depth"])
        col = (case["room"], case["carrier_hz"])
        if len(rows) != 36 or {r["link"] for r in rows} != set(range(36)):
            raise ValueError("expected 36 distinct records per case from --details")
        if any(
            not r.get("valid")
            or any(
                r[k] is None or not math.isfinite(r[k])
                for k in ("active", "omitted", "full", "peak_absolute")
            )
            for r in rows
        ):
            raise ValueError("incomplete reference, use JSON for failure analysis")
        cells.add((identity, col))
    if (
        len(cases) != 42
        or len(cells) != 42
        or len({x for x, y in cells}) != 7
        or len({y for x, y in cells}) != 6
    ):
        raise ValueError("full 7 by 6 case matrix required")
    summary = data["summary"]
    if (
        summary["files"] != 42
        or summary["links"] != 1512
        or summary["paths"] != sum(r["paths"] for c in cases for r in c["details"])
    ):
        raise ValueError("summary mismatch")
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    if he is not None:
        _check_he(cases, he)
    extra = json.dumps(he, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    prefix, suffix = _PAGE.split("__DATA__")
    return prefix + encoded + suffix.replace("__HE__", extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--he", type=Path, help="optional full he_4115 report")
    args = parser.parse_args()
    he = json.loads(args.he.read_text(encoding="utf-8-sig")) if args.he else None
    page = render(json.loads(args.input.read_text(encoding="utf-8-sig")), he)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(page)


if __name__ == "__main__":
    main()
