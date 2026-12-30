'use strict';
(() => {
  const record = window.OPTICAL_CASE, host = document.getElementById('optical-replay');
  if (!host || !record) return;
  const controls = document.createElement('div');
  controls.className='controls';
  function select(label, values) {
    const wrap = document.createElement('label'), box=document.createElement('select');
    wrap.append(label+' ',box); controls.append(wrap);
    for (const [value, name] of values) box.add(new Option(name,value));
    box.onchange=render;
    return box;
  }
  const view=select('Observed camera',[['exterior','Exterior'],['wrist','Wrist']]);
  const encoder=select('Regional displacement',[['released_dino','Released DINO'],['released_v1c','Original INERTIA']]);
  const slider=document.createElement('input');slider.type='range';slider.min='0';slider.max='5';slider.value='4';slider.oninput=render;
  const wrap=document.createElement('label');wrap.append('Observed time and optical twin ',slider);controls.append(wrap);
  const grid=document.createElement('div');grid.className='stagegrid';
  const im=document.createElement('img');im.width=256;im.height=256;im.alt='Selected frame from the native camera';
  im.style.imageRendering='pixelated';const graphic=document.createElement('canvas');graphic.width=256;graphic.height=256;
  graphic.setAttribute('aria-label','Four-by-four regional feature displacement over the four physical controls');
  const imagePane=document.createElement('div'),mapPane=document.createElement('div');
  const left=document.createElement('h3'),right=document.createElement('h3');
  right.textContent='4 × 4 regional change over the physical motion';
  imagePane.append(left,im);mapPane.append(right,graphic);grid.append(imagePane,mapPane);
  const text=document.createElement('p');text.className='note';
  host.append(controls,grid,text);
  function render(){
    const j=Number(slider.value), at=Math.min(4,j), channel=view.value, data=record.distances[encoder.value][channel];
    im.src='optical_case/'+channel+'_'+j+'.png';
    left.textContent=j===5?'Same control · shifted pixel twin':'Measured control '+record.ticks[at];
    const ctx=graphic.getContext('2d');ctx.clearRect(0,0,256,256);
    data.patches.forEach((value,i)=>{
      const frac=Math.min(1,value/Math.max(data.source_p95,1e-9)), x=(i%4)*64, y=Math.floor(i/4)*64;
      ctx.fillStyle='rgb('+Math.round(242-208*frac)+','+Math.round(249-119*frac)+','+Math.round(245-132*frac)+')';
      ctx.fillRect(x,y,64,64);ctx.strokeStyle='white';ctx.strokeRect(x,y,64,64);
    });
    text.textContent='Measured hand displacement '+record.eef_mm[at].toFixed(1)+' mm from the first shown frame. Across the four physical controls, regional feature distance was '+data.physical.toFixed(3)+'. Shifting the final frame alone gave '+data.jitter.toFixed(3)+'. The map compares controls '+record.ticks[0]+' and '+record.ticks[4]+'. Darker cells indicate greater feature change. Saturation is the 95th percentile of the source camera’s regional distances.';
  }
  render();
})();
