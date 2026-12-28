// Run in the generated guide to render a static, standalone GitHub figure.
() => {
 const panels=['Extend an edge','Screen risky paths','Bridge a gap'];
 const captions=['Grow from three anchor rows','Stop individual paths early','Join two registered edges'];
 let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 430" width="1320" height="430" role="img" aria-labelledby="bannerTitle"><title id="bannerTitle">Ribbon tools for papyrus meshes. Orange anchors, green proposals and open mesh cells. Illustration only.</title><rect width="1320" height="430" rx="20" fill="#0c282c"/>';
 function label(x,y,t,size=18,color='#d9ece8',font='sans-serif',extra=''){
   return '<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-family="'+font+'" fill="'+color+'" '+extra+'>'+t+'</text>';
 }
 svg+=label(38,50,'OIS-A   /   RIBBON   /   PAPYRUS MESH TOOLS',18,'#a9dbcc','monospace','letter-spacing="2" font-weight="bold"');
 [['Given mesh','#ffcb8f',760],['Proposal','#69e7c4',938],['Open grid','#719092',1096]].forEach(([name,c,x])=>{
  svg+='<rect x="'+x+'" y="33" width="16" height="16" rx="3" fill="'+c+'"/>'+label(x+25,48,name,18);
 });
 svg+='<path d="M38 76H1282M446 100V366M875 100V366" stroke="#315056"/>';
 for(let i=0;i<3;i++){
   setMode(i);
   const x=38+i*428;
   svg+=label(x,130,'0'+(i+1),18,'#9acabe','monospace')+label(x+42,131,panels[i],33,'#fff9ec','serif');
   let elems=[...el('drawing').children].filter(e=>e.tagName==='circle'||(e.tagName==='path'&&e.hasAttribute('stroke-opacity')));
   svg+='<g transform="translate('+(x-26)+' 116) scale(.588)">'+elems.map(e=>e.outerHTML).join('')+'</g>';
   svg+=label(x,358,captions[i],20);
 }
 svg+=label(38,405,'SCHEMATIC',15,'#9acabe','monospace','letter-spacing="2"');
 svg+=label(1016,405,'Open interactive guide  →',19,'#a7f5d9');
 return svg+'</svg>';
}
