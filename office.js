"use strict";
const {inflateSync,deflateRawSync,crc32}=require("node:zlib");
const templates=require("./office-templates.json");
const xml=s=>String(s).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g,"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const clean=s=>s.replace(/\*\*|__|\x60/g,"").replace(/^[-*]\s+/,"• ").trim();

// Fixed ASCII entry names, UTF-8 XML bodies, ordinary ZIP32 archives.
function zip(parts){
  const data=[], directory=[];
  let offset=0;
  for(const [path,body] of Object.entries(parts)){
    const name=Buffer.from(path), bytes=Buffer.from(body), compressed=deflateRawSync(bytes);
    const local=Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50);
    local.writeUInt16LE(20,4);
    local.writeUInt16LE(8,8);
    local.writeUInt16LE(33,12);
    local.writeUInt32LE(crc32(bytes),14);
    local.writeUInt32LE(compressed.length,18);
    local.writeUInt32LE(bytes.length,22);
    local.writeUInt16LE(name.length,26);
    const record=Buffer.alloc(46);
    record.writeUInt32LE(0x02014b50);
    record.writeUInt16LE(20,4);
    local.copy(record,6,4);
    record.writeUInt32LE(offset,42);
    directory.push(record,name);
    data.push(local,name,compressed);
    offset+=30+name.length+compressed.length;
  }
  const central=Buffer.concat(directory), end=Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50);
  end.writeUInt16LE(directory.length/2,8);
  end.writeUInt16LE(directory.length/2,10);
  end.writeUInt32LE(central.length,12);
  end.writeUInt32LE(offset,16);
  return Buffer.concat([...data,central,end]);
}

function slides(content,title){
  const pages=[];
  let heading=title, lines=[];
  const flush=()=>{if(lines.length) pages.push({heading,lines});lines=[];};
  for(const raw of content.split(/\r?\n/)){
    let line=clean(raw);
    if(!line) continue;
    if(/^(#{1,6}\s+|slide\s+\d+\s*[:.-])/i.test(line)){
      flush();
      heading=line.replace(/^(#{1,6}\s+|slide\s+\d+\s*[:.-]\s*)/i,"");
      continue;
    }
    while(line){
      let n=110;
      if(line.length>n){
        const space=line.lastIndexOf(" ",n);
        if(space>50)n=space;
        if(/[\uD800-\uDBFF]/.test(line[n-1]))n--;
      }
      lines.push(line.slice(0,n));
      line=line.slice(n).trim();
      if(lines.length===4)flush();
    }
  }
  flush();
  if(!pages.length)pages.push({heading:title,lines:[clean(content)]});
  if(pages.length>99)throw Error("Please shorten the text to under 100 slides.");
  return [{heading:title,lines:[]},...pages];
}

function office(format,title,content){
  const parts=JSON.parse(inflateSync(Buffer.from(templates[format],"base64")));
  if(format==="docx"){
    const paragraphs=content.split(/\r?\n/).map(line=>{
      const heading=/^#+\s/.test(line);
      return '<w:p><w:pPr>'+(heading?'<w:pStyle w:val="Heading1"/>':'')+'<w:spacing w:after="140"/></w:pPr><w:r><w:t xml:space="preserve">'+xml(clean(line.replace(/^#+\s+/,"")))+'</w:t></w:r></w:p>';
    }).join("");
    const key="word/document.xml";
    parts[key]=parts[key].replace(/<w:p>(?:(?!<\/w:p>)[\s\S])*?BODY_SLOT[\s\S]*?<\/w:p>/,()=>paragraphs).replace("TITLE_SLOT",()=>xml(title));
    return zip(parts);
  }
  const pages=slides(content,title), total=pages.length;
  const type="[Content_Types].xml", rel="ppt/_rels/presentation.xml.rels", pres="ppt/presentation.xml";
  parts[type]=parts[type].replace(/<Override PartName="\/ppt\/slideMasters\/slideMaster2.xml"[^>]*\/>/,"");
  const duplicates=Object.keys(parts).filter(k=>/(slide|notesSlide)2\.xml/.test(k));
  const types=parts[type].match(/<Override PartName="[^"]*\/(?:slide|notesSlide)2\.xml"[^>]*\/>/g).join("");
  for(let i=3;i<=total;i++){
    for(const k of duplicates){
      const key=k.replace("2.xml",i+".xml");
      parts[key]=parts[k].replace(/((?:notesSlide|slide))2\.xml/g,"$1"+i+".xml").replace("<a:t>2</a:t>","<a:t>"+i+"</a:t>");
    }
    parts[type]=parts[type].replace("</Types>",types.replaceAll("2.xml",i+".xml")+"</Types>");
    parts[rel]=parts[rel].replace("</Relationships>",'<Relationship Id="page'+i+'" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide'+i+'.xml"/></Relationships>');
    parts[pres]=parts[pres].replace("</p:sldIdLst>",'<p:sldId id="'+(255+i)+'" r:id="page'+i+'"/></p:sldIdLst>');
  }
  pages.forEach(({heading,lines},index)=>{
    const key="ppt/slides/slide"+(index+1)+".xml";
    parts[key]=parts[key].replace(/TITLE_SLOT|HEAD_SLOT|PAGE_SLOT|LINE_SLOT_\d/g,token=>{
      if(token==="PAGE_SLOT")return (index+1)+" / "+total;
      if(token.startsWith("LINE"))return xml(lines[Number(token.slice(-1))]||"");
      return xml(heading);
    });
  });
  parts["docProps/core.xml"]=parts["docProps/core.xml"].replace("TITLE_SLOT",()=>xml(title));
  parts["docProps/app.xml"]=parts["docProps/app.xml"].replace("<Slides>2","<Slides>"+total).replace("<Notes>2","<Notes>"+total)
    .replace(/<HeadingPairs>[\s\S]*?<\/TitlesOfParts>/,"");
  return zip(parts);
}
module.exports={office};
