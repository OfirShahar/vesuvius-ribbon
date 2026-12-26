"""Generate an offline, seed-only review page. No marks or predicted surfaces embedded."""
from base64 import b64encode
import json
from .boundary import ROWS, STATIONS


def write(folder):
    files = {
        r: b64encode((folder / f"ct-{r}.png").read_bytes()).decode("ascii")
        for r in ROWS
    }
    text = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PHerc0306B | Independent CT review</title>
<style>
body{background:#191919;color:#eee;margin:0 auto;padding:1.5em;max-width:1293px;font:16px/1.5 system-ui}
h1{font-size:1.5em;margin:0} canvas{display:block;width:100%;cursor:crosshair}button{font:inherit;color:white;background:#393939;padding:6px 14px;border:1px solid #777;border-radius:5px;margin:4px}
button[aria-pressed=true],#save{background:#086752}small{color:#ccc}#stats{font-variant-numeric:tabular-nums}#nav{display:inline-block}
</style>
<h1>PHerc0306B &nbsp; / &nbsp; Independent CT review</h1>
<p>Start with the yellow seed. Follow the same layer to the right. Click its estimated center at each blue station from 40 to 220 voxels. Leave the station blank when the path is unclear or the layer ends. Click again to adjust a mark. Shift-click to clear it.</p>
<div id="nav"></div><button id="save">Save estimates as JSON</button>
<canvas id="view" width="1293" height="615"></canvas>
<p id="stats"></p>
<small>Marks stay in this tab until you download them. Reloading clears them. Private CT review derived from Vesuvius Challenge PHerc0306B under CC BY-NC 4.0. Native scan 20250521133212. XY rotated to the seed direction, contrast adjusted. No solver predictions.</small>
<script>
const files=FILES, stations=STATIONS, rows=ROWS;
const offsets=Object.fromEntries(rows.map(r=>[r,stations.map(()=>null)]));
const canvas=document.getElementById('view'), ctx=canvas.getContext('2d');
let current, frame;
function locate(x,y){
 const u=(x-227.5)/4, v=(y-312.5)/4;
 const i=stations.findIndex(t=>Math.abs(t-u)<=9);
 return i<0 || Math.abs(v)>70 ? null : [i,Math.round(v*4)/4];
}
function draw(){
 if(!frame)return;
 ctx.drawImage(frame,0,0);
 offsets[current].forEach((v,i)=>{
   if(v===null)return;
   ctx.beginPath(); ctx.arc(227.5+4*stations[i],312.5+4*v,6,0,2*Math.PI);
   ctx.lineWidth=3;ctx.strokeStyle='#fa55ec';ctx.stroke();
 });
 document.getElementById('stats').textContent='Row '+current+'   /   '+stations.map((x,i)=>x+' → '+(offsets[current][i]??'blank')).join('     |     ');
}
function show(r){
 current=r;frame=null;
 ctx.clearRect(0,0,canvas.width,canvas.height);
 document.querySelectorAll('#nav button').forEach(b=>b.setAttribute('aria-pressed',String(+b.value===r)));
 const img=new Image();img.onload=()=>{if(current===r){frame=img;draw()}};
 img.src='data:image/png;base64,'+files[r];
}
rows.forEach(r=>{const b=document.createElement('button');b.textContent='Row '+r;b.value=r;b.onclick=()=>show(r);document.getElementById('nav').append(b)});
canvas.onclick=e=>{
 if(!frame)return;
 const box=canvas.getBoundingClientRect();
 const hit=locate((e.clientX-box.left)*canvas.width/box.width,(e.clientY-box.top)*canvas.height/box.height);
 if(hit){offsets[current][hit[0]]=e.shiftKey?null:hit[1];draw()}
};
document.getElementById('save').onclick=()=>{
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify({stations,offsets},null,2)],{type:'application/json'}));
 a.download='boundary-marks.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
show(rows[0]);
</script></html>"""
    (folder / "index.html").write_text(
        text.replace("STATIONS", json.dumps(STATIONS))
        .replace("ROWS", json.dumps(ROWS))
        .replace("FILES", json.dumps(files))
    )
