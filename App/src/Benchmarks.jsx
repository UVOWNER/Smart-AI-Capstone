import {useEffect,useState} from 'react';

export default function Benchmarks({active}){
  const [rows,change]=useState(null), [err,error]=useState(false);
  const [repeat,setRepeat]=useState(0);
  useEffect(()=>{
    if(!active)return;
    const ctrl=new AbortController();
    error(false);change(null);
    fetch('/api/benchmarks',{signal:ctrl.signal,cache:'no-store'}).then(r=>{if(!r.ok)throw new Error();return r.json();})
      .then(d=>change(d.rows)).catch(()=>{if(!ctrl.signal.aborted)error(true);});
    return ()=>ctrl.abort();
  },[active,repeat]);
  return <section className="studio">
    <div className="studio-intro"><div><div className="micro">Group 19-310 &nbsp; / &nbsp; Evaluation</div><h2>Local test results</h2><p>Controlled grading keys, scanner tests and handwriting samples. No teacher agreement study.</p></div><button onClick={()=>setRepeat(n=>n+1)}>Refresh records</button></div>
    {err?<div role="alert">No connection to the results service.</div>:rows===null?<p>Reading local records…</p>:!rows.length?<p>No complete trials found in eval/exhibition.</p>:<div className="grid-2">{rows.map(r=><article className="card" key={r.name}>
      <div className="row-between"><h3 className="card-title">{r.name}</h3><strong style={{color:'var(--emerald)',fontSize:27}}>{+(100*r.k/r.n).toFixed(2)}%</strong></div>
      <div style={{height:8,borderRadius:8,background:'var(--surface-hover)',margin:'14px 0'}}><div style={{background:'var(--emerald)',height:8,width:`${100*r.k/r.n}%`,borderRadius:8}}/></div>
      <p><b>{r.k} / {r.n}</b> &nbsp; {r.detail}</p></article>)}</div>}
    <div className="card"><h3 className="card-title">How to interpret the results</h3><p>Grading uses controlled examples and a predefined key. These trials do not measure agreement with teachers on real homework. The scanner checks geometry and image properties; cropped content still needs visual review. Every failed request counts as a miss.</p></div>
  </section>;
}
