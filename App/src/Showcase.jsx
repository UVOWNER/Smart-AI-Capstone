import { useEffect, useRef, useState } from 'react';
import MathText from './MathText';
import PhoneBridgePanel from './PhoneBridgePanel';
import './showcase.css';
import physics from './physics.json';
import science from './science6.json';

const sheet = new URLSearchParams(window.location.search).get('sheet');
const six = /^(physics6|chemistry6)(-ar)?$/.exec(sheet || '');
const subject = six?.[1];
const lang = six?.[2] ? 'ar' : 'en';
const worksheet = six && `/exhibition/${subject}-${lang}`;
const subjectName = subject === 'chemistry6' ? 'Chemistry' : 'Physics';
const physicsLang = sheet === 'physics' ? 'en' : sheet === 'physics-ar' ? 'ar' : null;
const publicLabels = {en:['State the law','Substitute the values','Calculate the result','Give the unit'],ar:['القانون','التعويض','الناتج العددي','الوحدة']};
const questions = six ? science[subject].map((q,i)=>{
  const part=q[lang];
  return {
    ...part, lang, topic:`${i+1}. ${part.type}`, points:q.points, manual:q.manual,
    checks:q.checks || q.points.map(()=>'model'), picture:`${worksheet}-q${i+1}`,
    reference:q.final ? `${part.solution}\n${q.final}` : part.solution,
  };
}) : physicsLang ? physics.map(({law,setup,value,unit,...versions}, i) => {
  const {topic,question} = versions[physicsLang];
  return {topic:`${i+1}. ${topic}`, question, lang:physicsLang, reference:`${law}; ${setup} = ${value} ${unit}`,
    rubric:physicsLang==='en' ? [
      `State ${law} or an equivalent law.`, `Show the substitution ${setup} or equivalent, independently of arithmetic.`,
      `Final number is ${value}, ignoring units.`, `Correct final unit: ${unit}.`
    ] : [
      `كتابة القانون أو ما يكافئه: ${law}`, `التعويض الصحيح أو ما يكافئه بغض النظر عن الحساب: ${setup}`,
      `الناتج العددي بغض النظر عن الوحدة: ${value}`, `الوحدة الصحيحة: ${unit}`
    ]};
}) : [
  { topic:'Mechanics', question:'A 2 kg cart accelerates at 3 m/s². Calculate the net force acting on it.', reference:'F = ma; 2 × 3 = 6 N',
    answers:['F = ma\nF = 2 × 3\nF = 6 N','F = ma\nF = 2 × 3\nF = 6 J','F = 2 + 3 = 5 J'],
    rubric:['State F = ma or its equivalent.','Show the correct substitution 2 × 3.','Final number is 6, ignoring units.','Correct final unit: N or newtons.'] },
  { topic:'Electricity',question:'A current of 2 A flows through a 6 Ω resistor. Calculate the voltage across it.',reference:'V = IR; 2 × 6 = 12 V',
    answers:['V = IR\n2 × 6 = 12 V','V = IR\n2 × 6 = 14 V','2 + 6 = 8 A'],
    rubric:['State Ohm’s law V = IR or equivalent.','Show the correct substitution 2 × 6.','Final number is 12, ignoring units.','Correct final unit: V or volts.'] },
  { topic:'Chemistry',question:'Find the number of moles in 36 g of water. Use a molar mass of 18 g/mol.',reference:'n = m / M; 36 / 18 = 2 mol',
    answers:['n = m / M\n36 / 18 = 2 mol','n = m / M\n36 / 18 = 2 g','36 + 18 = 54 g'],
    rubric:['State n = m/M or equivalent.','Show the substitution 36 / 18.','Final number is 2, ignoring units.','Correct final unit: mol or moles.'] },
  { topic:'العربية',lang:'ar', question:'تتحرك سيارة بسرعة ثابتة ٥ م/ث لمدة ٤ ثوانٍ. احسب المسافة التي قطعتها.',reference:'المسافة = السرعة × الزمن = ٥ × ٤ = ٢٠ متر',
    answers:['المسافة = السرعة × الزمن\n٥ × ٤ = ٢٠ متر','المسافة = السرعة × الزمن\n٥ × ٤ = ٢٠ ثانية','٥ + ٤ = ٩ ثوانٍ'],
    rubric:['قانون المسافة = السرعة × الزمن','التعويض الصحيح: ٥ × ٤','الناتج العددي ٢٠ بغض النظر عن الوحدة','وحدة المسافة الصحيحة هي المتر'] },
];
function preset(i) {
  const p=questions[i];
  const points=p.points || [3,2,3,2], checks=p.checks || ['model','model','number','unit'];
  return {question:p.question,reference:p.reference,lang:p.lang||'en',text:p.answers?.[1]??'',criteria:p.rubric.map((label,n)=>({label,points:points[n],check:checks[n]}))};
}

function DrawingReview({item}) {
  const [earned,setEarned]=useState([]);
  const isAr=item.lang==='ar';
  const score=item.points.reduce((s,pts,i)=>s+(earned[i]?pts:0),0);
  return <section className="work-panel marked" dir={isAr?'rtl':'ltr'}>
    <div className="result-heading"><b>{isAr?'مراجعة المعلم للرسم':'Teacher drawing review'}</b></div>
    <div className="work-body">
      <p>{isAr?'راجع الرسم على الورقة. حدّد البنود التي حققها الطالب وسجّل الدرجة قبل الانتقال للسؤال التالي.':'Check the paper drawing yourself. Tick the criteria it meets and record the mark before switching questions.'}</p>
      <details className="guides drawing-key">
        <summary>{isAr?'عرض الحل وتوزيع الدرجات':'Reveal drawing and marking guide'}</summary>
        <img className="sheet-art" src={`${item.picture}-solution.png`} alt={item.solution}/>
        <p>{item.solution}</p>
        {item.rubric.map((label,i)=><label className="criterion" key={label}>
          <input type="checkbox" checked={!!earned[i]} onChange={e=>setEarned({...earned,[i]:e.target.checked})}/>
          <span>{label}</span><b>{item.points[i]}</b>
        </label>)}
        <strong aria-live="polite">{isAr?'درجة المعلم':'Teacher mark'}: <bdi dir="ltr">{score} / 5</bdi></strong>
      </details>
    </div>
  </section>;
}
async function send(route,body) {
  const form=body instanceof FormData;
  const res=await fetch('/api/'+route,{method:'POST',headers:form?{}:{'Content-Type':'application/json'},body:form?body:JSON.stringify(body),signal:AbortSignal.timeout(200000)});
  if (!res.ok) {
    const d=await res.json().catch(()=>({}));
    throw new Error(d.error||(typeof d.detail==='string'?d.detail:'Check the input and try again.'));
  }
  return route==='scan'?res:res.json();
}
const photoForm=(name,file)=>{const fd=new FormData();fd.append(name,file,'work.jpg');return fd;};

export default function Showcase({health,go}) {
  const [index,setIndex]=useState(0), [work,setWork]=useState(()=>preset(0));
  const [grade,setGrade]=useState(null),[error,setError]=useState(''),[stage,setStage]=useState('');
  const [image,setImage]=useState(null),[original,setOriginal]=useState(false),[engine,setEngine]=useState('');
  const [elapsed,setElapsed]=useState(0), [custom,setCustom]=useState(false),[review,setReview]=useState(null);
  const [edited,setEdited]=useState(false), [timer,setTimer]=useState(null);
  const [source,setSource]=useState('');
  const [espLive,setEspLive]=useState(false),[espUrl,setEspUrl]=useState(null),[espErr,setEspErr]=useState('');
  const [phoneOpen,setPhoneOpen]=useState(false);
  const input=useRef(null),output=useRef(null);
  const busy=!!stage, ar=work.lang==='ar', dir=ar?'rtl':'ltr';
  const item=six&&!custom ? questions[index] : null;
  const manual=item?.manual;
  const publicLabel=i=>item ? (lang==='ar'?`البند ${i+1}`:`Criterion ${i+1}`) : publicLabels[physicsLang]?.[i];
  const total=work.criteria.reduce((s,c)=>s+(Number(c.points)||0),0);
  const available=health?.engine?.local_online && health?.rag_loaded;
  useEffect(()=>()=>{ if(image){URL.revokeObjectURL(image.rawUrl);URL.revokeObjectURL(image.url);} },[image]);
  useEffect(()=>{
    if(!timer)return;
    const id=setInterval(()=>setElapsed((performance.now()-timer)/1000),100);
    return ()=>clearInterval(id);
  },[timer]);
  const update=patch=>{setWork(w=>({...w,...patch}));setGrade(null);setReview(null);setError('');};
  const changeCriterion=(i,patch)=>update({criteria:work.criteria.map((r,j)=>j===i?{...r,...patch}:r)});
  useEffect(()=>{
    if(!espLive)return;
    let stop=false,last=null;
    const ctrl=new AbortController();
    setEspErr('');
    (async()=>{
      while(!stop){
        try{
          const r=await fetch('/preview?rotate=180',{cache:'no-store',signal:ctrl.signal});
          if(r.status===200){
            const u=URL.createObjectURL(await r.blob());
            if(stop){URL.revokeObjectURL(u);break;}
            setEspUrl(u);setEspErr('');
            if(last)URL.revokeObjectURL(last);
            last=u;
          }else if(r.status!==204){
            const d=await r.json().catch(()=>({}));
            if(!stop)setEspErr(d.error||`ESP32-CAM preview failed (HTTP ${r.status}).`);
          }
        }catch(e){
          if(!stop && e.name!=='AbortError')setEspErr('Cannot contact local server for ESP32-CAM preview.');
        }
        await new Promise(r2=>setTimeout(r2,800));
      }
    })();
    return()=>{stop=true;ctrl.abort();if(last)URL.revokeObjectURL(last);setEspUrl(null);};
  },[espLive]);
  function reset(i,blank=false){
    setEspLive(false);setPhoneOpen(false);
    setIndex(i);setEngine('');setImage(null);setEdited(false);setOriginal(false);setCustom(blank);setSource('');
    update(blank?{question:'',reference:'',lang:'en',text:'',criteria:[{label:'',points:5},{label:'',points:5}]}:preset(i));
  }
  async function run(label,fn) {
    if (busy)return;
    setGrade(null);setReview(null);setError('');setStage(label);setElapsed(0);setTimer(performance.now());
    try {await fn();}catch(e){setError(e.name==='TimeoutError'?'The model timed out. Retry once the local engine is ready.':e.message);}
    finally{setStage('');setTimer(null);}
  }
  async function transcribe(file){
    setStage(ar?'Reading Arabic handwriting':'Reading the answer');
    setEngine('');update({text:''});setEdited(false);
    const fd=photoForm('images',file);fd.append('lang',work.lang);
    const d=await send('ocr',fd);
    if(!d.text?.trim())throw new Error('No readable text. Try a closer photo.');
    setEngine(d.engine);setEdited(false);update({text:d.text});
  }
  function scan(file,kind='upload'){
    if(!file && kind==='upload')return;
    if(kind==='esp')setEspLive(false);
    run(kind==='esp'?'Capturing from ESP32-CAM':'Checking focus and page edges',async()=>{
      if(kind!=='upload'){
        const r=await fetch(kind==='esp'?'/capture?quality=max&rotate=180':'/force-example.jpg',{cache:'no-store',signal:AbortSignal.timeout(50000)});
        if(!r.ok||!r.headers.get('content-type')?.startsWith('image/')){
          const d=kind==='esp'?await r.json().catch(()=>({})):{};
          throw new Error(kind==='esp'?(d.error||'Camera unavailable. Run CONNECT_CAM.bat or choose a saved photo.'):'Example file unavailable. Choose a photo.');
        }
        file=await r.blob();
      }
      if(file.size>10*1024*1024)throw new Error('Choose a photo smaller than 10 MB.');
      setEngine('');update({text:''});setOriginal(false);setImage(null);setEdited(false);setSource(kind);
      setStage('Checking focus and page edges');
      const fd=photoForm('image',file);fd.append('enhance','1');fd.append('mode','color');
      const r=await send('scan',fd);const meta=JSON.parse(r.headers.get('x-scan-meta')||'{}');
      const clean=await r.blob();
      setImage({file,clean,meta,url:URL.createObjectURL(clean),rawUrl:URL.createObjectURL(file)});
      if(meta.quality?.ok && !meta.recovered)await transcribe(clean);
      else setError('Check the image before reading. Retake the photo or choose “Read this view” if the work is legible.');
    });
  }
  function rotateView(){
    run('Rotating the photo',async()=>{
      const bitmap=await createImageBitmap(original?image.file:image.clean);
      const canvas=document.createElement('canvas');canvas.width=bitmap.height;canvas.height=bitmap.width;
      const ctx=canvas.getContext('2d');ctx.translate(canvas.width,0);ctx.rotate(Math.PI/2);ctx.drawImage(bitmap,0,0);bitmap.close();
      const clean=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.96));
      if(!clean)throw new Error('Cannot rotate this image.');
      setImage({...image,clean,url:URL.createObjectURL(clean),rawUrl:URL.createObjectURL(image.file)});
      setOriginal(false);setEngine('');update({text:''});
    });
  }
  const assess=()=>run('Applying your marking guide',async()=>{
    const request=item?.data ? {...work,question:`${work.question}\n${item.data}`} : work;
    const result=await send('mark',request);setGrade(result);setReview({score:result.score,feedback:result.feedback});
    if(window.innerWidth<880)requestAnimationFrame(()=>output.current?.scrollIntoView({block:'start'}));
  });
  return <div className="studio">
    <div className="studio-intro"><div><div className="micro"><i/> LIVE WORKBENCH &nbsp; / &nbsp; GROUP 19-310</div>
      {six||physicsLang?<><h2>{subjectName} worksheet</h2><p>{six?'Six questions · 30 points · Teacher checks the drawing.':'Choose a question and scan just its answer box. Check the transcription before grading.'}</p></>:<><h2>Grade a STEM answer</h2><p>Try a response, photograph a solution, or write your own marking guide.</p></>}</div>
      <div className="studio-links"><button onClick={()=>go('ask')}>Ask the textbook ↗</button><button onClick={()=>go('benchmarks')}>Test results ↗</button></div>
    </div>
    {!physicsLang&&<div className="sheet-links">
      {six?<><a href={`${worksheet}.pdf`} target="_blank" rel="noreferrer">Worksheet PDF ↗</a>
        <a href={`?sheet=${subject}${lang==='ar'?'':'-ar'}`}>{lang==='ar'?'English':'العربية'}</a>
        <a href={`?sheet=${subject==='chemistry6'?'physics6':'chemistry6'}${lang==='ar'?'-ar':''}`}>{subject==='chemistry6'?'Physics':'Chemistry'}</a>
        <a href="/">All examples</a></>:<><span>Six-question worksheets</span><a href="?sheet=physics6">Physics</a><a href="?sheet=chemistry6">Chemistry</a><a href="?sheet=physics6-ar">الفيزياء</a><a href="?sheet=chemistry6-ar">الكيمياء</a></>}
    </div>}
    <div className="study-layout">
      <fieldset disabled={busy} className="work-panel">
        <div className="work-tabs">{questions.map((q,i)=><button key={q.topic} aria-pressed={!custom&&index===i} onClick={()=>reset(i)}>{q.topic}</button>)}<button aria-pressed={custom} onClick={()=>reset(0,true)}>+ Custom</button></div>
        <div className="work-body">
          {item?<><div dir={dir} className="sheet-question"><b>{item.title}</b><p>{work.question}</p></div>
            <img className={`sheet-art ${manual?'drawing':''}`} key={item.picture} src={`${item.picture}.png`} alt={item.data||item.title}/></>:<>
          <div className="micro">01 &nbsp; Question <select aria-label="Response language" value={work.lang} onChange={e=>update({lang:e.target.value})}><option value="en">English</option><option value="ar">العربية</option></select></div>
          <textarea className="question-edit" aria-label="Question" dir={dir} rows="2" value={work.question} placeholder="Type a STEM question…" onChange={e=>update({question:e.target.value})}/>
          </>}
          {!manual&&<>
          <div className="print-only" dir={dir}>{!item&&work.question}<p><b>{ar?'إجابة الطالب':'Student response'}</b></p>{work.text}</div>
          <details key={physicsLang||six?`${custom}-${index}`:String(custom)} open={custom||undefined} className="guides"><summary>Reference & marking guide <b>{total} pts</b></summary>
            {custom&&!image&&<button onClick={()=>update({question:'Describe the magnitude and direction of a zero vector.',lang:'en',reference:'It has zero magnitude. Its direction is undefined.',criteria:[{label:'The magnitude is zero.',points:5},{label:'It has no defined direction.',points:5}],text:''})}>Use zero-vector guide for a notebook photo</button>}
            <textarea aria-label="Reference answer" className="textarea" dir={dir} value={work.reference} placeholder="Expected solution" onChange={e=>update({reference:e.target.value})}/>
            <p>Choose AI for reasoning. Number and Unit compare simple final quantities with the reference. Other formats need review.</p>
            {work.criteria.map((r,i)=><div className="guide-line" key={i}><input aria-label={'Criterion '+(i+1)} dir={dir} className="input" value={r.label} onChange={e=>changeCriterion(i,{label:e.target.value,check:'model'})} placeholder="What earns these points?"/><select aria-label={'Check '+(i+1)} value={r.check||'model'} onChange={e=>changeCriterion(i,{check:e.target.value})}><option value="model">AI</option><option value="number">Number</option><option value="unit">Unit</option></select><input className="input" aria-label={'Points '+(i+1)} type="number" min="1" max="100" value={r.points} onChange={e=>changeCriterion(i,{points:e.target.value===''?'':+e.target.value})}/><button aria-label="Remove criterion" disabled={work.criteria.length===1} onClick={()=>update({criteria:work.criteria.filter((_,j)=>i!==j)})}>×</button></div>)}
            <button disabled={work.criteria.length===8} onClick={()=>update({criteria:[...work.criteria,{label:'',points:1}]})}>+ Add criterion</button>
          </details>
          <div className="micro answer-head">02 &nbsp; Student answer<div className="capture-options"><button type="button" onClick={()=>{setEspLive(false);setPhoneOpen(v=>!v);}} title="Snap a photo on your phone and receive it here automatically">{phoneOpen?'Close phone':'Phone snap'}</button><button type="button" onClick={()=>{setPhoneOpen(false);setEspLive(v=>!v);}} title="Toggle live ESP32-CAM preview (180° rotated)">{espLive?'Stop preview':'Live preview'}</button><button onClick={()=>scan(null,'esp')} title="Capture one page, rotated 180°. No page turn.">ESP32</button><button onClick={()=>input.current.click()}>＋ Scan a photo</button></div></div>
          <input type="file" aria-label="Upload response" hidden ref={input} accept="image/*" onChange={e=>{scan(e.target.files[0]);e.target.value='';}}/>
          {phoneOpen&&<PhoneBridgePanel compact active={phoneOpen} onPhoto={blob=>{setPhoneOpen(false);scan(blob,'upload');}}/>}
          {espLive&&<div className="scan-preview">{espUrl?<img src={espUrl} alt="ESP32-CAM live preview"/>:<p>Connecting to ESP32-CAM…</p>}{espErr&&<div role="alert" className="alert alert-warn">{espErr}</div>}<button type="button" onClick={()=>scan(null,'esp')}>Capture this frame</button> <button type="button" onClick={()=>setEspLive(false)}>Close preview</button></div>}
          {image&&<div className="scan-preview"><img src={original?image.rawUrl:image.url} alt={original?'Original submission':'Processed submission'}/>
            <p>{source==='sample'?'Rendered example · ':source==='esp'?'ESP32 · 180° · ':''}{image.meta.found?'Page cropped':'Full frame'} · Sharpness {Math.round(image.meta.quality?.sharpness_laplacian)} · Brightness {image.meta.quality?.mean_brightness}</p>
            {image.meta.quality?.warnings?.map(w=><div key={w}>{w}</div>)}
            <button onClick={()=>setOriginal(v=>!v)}>{original?'Show processed':'Show original'}</button> <button onClick={rotateView}>Rotate 90°</button> <button onClick={()=>run('Transcribing',()=>transcribe(original?image.file:image.clean))}>Read this view</button>
            <button onClick={()=>{setImage(null);setEngine('');update({text:''});}}>Remove</button></div>}
          <textarea aria-label="Student answer" className="answer-edit" dir={dir} rows={4} value={work.text} placeholder="Type or scan the student’s work here…" onChange={e=>{update({text:e.target.value});setEdited(true);}}/>
          {engine&&<p className="engine-info">{engine} · {edited?'Edited':'Review symbols before grading'}</p>}
          {!physicsLang&&!six&&!custom&&!image&&<div className="samples"><span>Example inputs</span>{['Complete','Partial','Incorrect'].map((s,i)=><button key={s} onClick={()=>update({text:questions[index].answers[i]})}>{s}</button>)}{index===0&&work.question===questions[0].question&&work.lang==='en'&&<button onClick={()=>scan(null,'sample')}>Scan printed sample</button>}</div>}
          {error&&<div role="alert" className="alert alert-warn">{error}</div>}
          <button className="grade-action" disabled={!available||![work.text,work.question,work.reference].every(x=>x.trim())||work.criteria.some(c=>!c.label.trim()||!Number.isInteger(c.points)||c.points<1||c.points>100)} onClick={assess}>{busy?'Processing…':available?'Grade answer':'Waiting for local AI'} <span>→</span></button>
          </>}
        </div>
      </fieldset>
      {manual?<DrawingReview item={item}/>:<div ref={output} className="work-panel marked" aria-live="polite">
        <div className="result-heading"><b>{grade?'AI suggestion':'Assessment'}</b><span className={'micro '+(busy?'working':'')}>{busy?elapsed.toFixed(1)+' s':grade?(grade.latency_ms/1000).toFixed(2)+' s':'READY FOR INPUT'}</span></div>
        <div className="work-body">
          <div className="score-block"><div className="score-dial" style={{'--arc':(grade?360*grade.score/grade.max_score:0)+'deg'}}><strong>{grade?grade.score:'–'}</strong><small>of {total}</small></div>
            <div><h3>{stage||(!grade?'Marking guide':grade.needs_review?'Review needed':grade.score===total?'Full credit':'Review the deductions')}</h3>
            <p>{busy?'Running a fresh request…':grade?`${grade.route.provider} · ${grade.route.model}${grade.retried?' · second pass':''}`:'Points are awarded for each criterion independently.'}</p></div></div>
          <div className="rubric-list" dir={dir}>{(grade?.criteria||work.criteria).map((r,i)=><div className={'criterion '+(grade?(r.awarded?'yes':'no'):'')} key={i}><i>{grade?(r.awarded?'✓':'−'):i+1}</i><span>{((physicsLang||six)&&!custom&&!grade?publicLabel(i):r.label)||'Criterion '+(i+1)}{grade&&r.method!=='model'&&<small style={{color:'var(--text-muted)'}}> · exact check</small>}</span><b dir="ltr">{grade?r.awarded:'–'} / {r.points}</b></div>)}</div>
          {grade?<><div className="feedback"><div className="micro">Suggested feedback</div><MathText text={grade.feedback} dir={dir}/></div>
            <details className="guides"><summary>Teacher review & print</summary><label>Final mark<input type="number" className="input" value={review.score} min={0} max={total} onChange={e=>setReview({...review,score:e.target.value})}/></label><textarea aria-label="Teacher feedback" rows={4} className="textarea" dir={dir} value={review.feedback} onChange={e=>setReview({...review,feedback:e.target.value})}/><button disabled={review.score===''||+review.score<0||+review.score>total} onClick={()=>window.print()}>Print reviewed copy / PDF</button></details>
            <div className="print-only"><b>Teacher mark: {review.score!=='' && +review.score>=0 && +review.score<=total?`${review.score} / ${total}`:'Pending review'}</b><p dir={dir}>{review.feedback}</p></div></>:<div className="next-step">{busy?'The assessment will appear here.':physicsLang||six?'Scan one answer box at a time. Check the transcription and record each score before switching questions.':'Try changing just the unit in the answer. Grade again to compare the marks.'}</div>}
        </div>
      </div>}
    </div>
    <div className="studio-note">Session only · No student record is saved here. Use Scanner & Grading for saved submissions.</div>
  </div>;
}
