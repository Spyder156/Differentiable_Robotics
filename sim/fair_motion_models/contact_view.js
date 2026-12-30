'use strict';
(() => {
  const data = window.CONTACT_EXAMPLE;
  if (!data) return;
  const container = document.getElementById('contact-example');
  const grid = document.createElement('div');
  grid.className='stagegrid';
  const title = document.createElement('h3');
  title.textContent=data.instruction;
  const intro = document.createElement('p');
  intro.textContent=`These two runs executed ${data.controls_identical} identical robot commands. The left image in each tile is the exterior view and the right image is the wrist view.`;
  const cards=data.members.map(member => {
    const card=document.createElement('div'); card.className='figure';
    const header=document.createElement('h3'); header.textContent=member.mode==='nominal'?'Original placement':'Displaced object';
    const im=document.createElement('img'); im.style.width='100%'; im.alt=`Synchronized exterior and wrist cameras for ${header.textContent.toLowerCase()}`;
    const measures=document.createElement('small');card.append(header,im,measures); grid.append(card);
    return {im,measures};
  });
  const controls=document.createElement('div');controls.className='controls';
  const slider=document.createElement('input');slider.type='range';slider.max=data.members[0].frames.length-1;slider.value=slider.max;slider.setAttribute('aria-label','Observed grasp assessment control');
  const timestamp=document.createElement('output');
  const render=() => {
    data.members.forEach((member,i)=>{
      const row=member.frames[Number(slider.value)];cards[i].im.src=row.file;
      cards[i].measures.textContent=`Measured lift ${row.height.toFixed(1)} mm · jaw aperture ${row.aperture.toFixed(1)} mm · bilateral grasp ${row.bilateral?'yes':'no'}`;
      timestamp.textContent=`Control ${row.tick} · ${((row.tick-data.cutoff)/20).toFixed(2)} s from assessment`;
    });
  };
  slider.addEventListener('input',render);controls.append(slider,timestamp);
  const note=document.createElement('p');note.className='caption';note.textContent='The simulator supplies the lift and grasp measurements displayed below the images. The camera readouts take only observations and receive the final outcome during source fitting. This example illustrates an outcome-changing displacement. Aggregate results include every eligible group.';
  container.append(title,intro,grid,controls,note);render();
})();
