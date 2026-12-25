// Optional rebuild from repo root with pptxgenjs, docx and jszip installed locally. Production reads the generated templates.
const Pptx=require('pptxgenjs'),Zip=require('jszip'),fs=require('fs'),z=require('zlib'),d=require('docx');
async function pack(bytes){
 const zip=await Zip.loadAsync(bytes), out={};
 for(const [path,file] of Object.entries(zip.files))if(!file.dir)out[path]=await file.async('string');
 return z.deflateSync(JSON.stringify(out)).toString('base64');
}
(async()=>{
const p=new Pptx();p.layout='LAYOUT_WIDE';p.author='Shiyam AI';p.title='TITLE_SLOT';
for(let n=0;n<2;n++){
 const s=p.addSlide(),cover=!n,ink=cover?'F4F8FC':'142544',mint=cover?'72E5C8':'007967';
 s.background={color:cover?'132541':'F8FAFD'};
 const tx=(str,x,y,w,h,size,color,bold=false)=>s.addText(str,{x,y,w,h,fontFace:'Aptos',fontSize:size,bold,color,margin:0,fit:'shrink',valign:'middle',breakLine:false});
 s.addShape(p.ShapeType.rect,{x:.83,y:.65,w:.5,h:.09,line:{transparency:100},fill:{color:mint}});
 tx('SHIYAM AI',1.51,.49,3,.4,13,mint,true);
 tx('PAGE_SLOT',11.5,.49,1,.4,13,mint,true);
 if(cover){
  tx('TITLE_SLOT',.83,1.54,11.4,4,48,ink,true);
  s.addShape(p.ShapeType.rect,{x:.83,y:6.45,w:11.6,h:.035,line:{transparency:100},fill:{color:mint}});
 }else{
  tx('HEAD_SLOT',.83,1.05,11.5,1.15,31,ink,true);
  for(let i=0;i<4;i++)tx('LINE_SLOT_'+i,.86,2.32+i*1.18,11.4,1.07,20,ink);
 }
}
const doc=new d.Document({creator:'Shiyam AI',sections:[{children:[new d.Paragraph({heading:d.HeadingLevel.TITLE,text:'TITLE_SLOT'}),new d.Paragraph('BODY_SLOT')]}]});
let data={pptx:await pack(await p.write({outputType:'nodebuffer'})),docx:await pack(await d.Packer.toBuffer(doc))};
fs.writeFileSync('office-templates.json',JSON.stringify(data));
})();
