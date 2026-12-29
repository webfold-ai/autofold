use serde::Deserialize;
use serde_json::{Value,json};
use autofold::{AutoUnit,DistillConfig,Witness,Decision};
use std::collections::BTreeSet;
pub const NAME:&str="autofold-api";
pub const PATH:&str="/v1/decide";
pub const INPUT:&str="text UTF-8, 1..4096 bytes; startup data has labels, witnesses and minimum internal holdout accuracy";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {text:String,class:usize}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Dataset {labels:Vec<String>,witnesses:Vec<Row>,min_holdout_accuracy:f64}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query{text:String}
pub struct Model { unit:AutoUnit,labels:Vec<String>,holdout:f64 }
fn valid_text(s:&str,max:usize)->bool{!s.trim().is_empty()&&s.len()<=max&&!s.chars().any(|c|c.is_control()&&!matches!(c,'\n'|'\r'|'\t'))}
impl Model {
 pub fn fit(bytes:&[u8])->Result<Self,&'static str>{
  let d:Dataset=serde_json::from_slice(bytes).map_err(|_|"invalid_operator_dataset")?;
  let n=d.labels.len();let m=d.witnesses.len();
  if !(2..=8).contains(&n)||!(16..=256).contains(&m)||!d.min_holdout_accuracy.is_finite()||!(0.5..=1.0).contains(&d.min_holdout_accuracy){return Err("dataset_bound");}
  if d.labels.iter().any(|s|!valid_text(s,100))||d.labels.iter().collect::<BTreeSet<_>>().len()!=n{return Err("invalid_labels");}
  let cut=autofold::holdout_cut(m,0.25);let mut fit=vec![0usize;n];let mut held=vec![0usize;n];let mut seen=BTreeSet::new();
  for (i,w) in d.witnesses.iter().enumerate(){
   if w.class>=n||!valid_text(&w.text,4096)||!seen.insert(w.text.trim()){return Err("invalid_or_duplicate_witness");}
   if i<cut {fit[w.class]+=1;}else{held[w.class]+=1;}
  }
  if fit.iter().any(|&k|k<2)||held.iter().any(|&k|k<1){return Err("class_coverage");}
  let rows:Vec<Witness>=d.witnesses.into_iter().map(|w|Witness{text:w.text,class:w.class}).collect();
  let cfg=DistillConfig{holdout_frac:0.25,min_holdout_accuracy:d.min_holdout_accuracy,n_rounds:32,..Default::default()};
  let unit=AutoUnit::distill(&rows,&cfg).map_err(|_|"distillation_refused")?;
  let holdout=unit.holdout_accuracy().filter(|x|x.is_finite()).ok_or("holdout_missing")?;
  Ok(Self{unit,labels:d.labels,holdout})
 }
 pub fn invoke(&self,bytes:&[u8])->Result<Value,&'static str>{
  let q:Query=serde_json::from_slice(bytes).map_err(|_|"invalid_query")?;
  if !valid_text(&q.text,4096){return Err("invalid_text");}
  let base=json!({"internal_holdout_accuracy":self.holdout,"external_calibration":false});
  match self.unit.decide(&q.text){
   Decision::FastPath{class,proba} if class<self.labels.len()&&proba.is_finite()&&(0.0..=1.0).contains(&proba)=>
    Ok(json!({"disposition":"candidate","label":self.labels[class],"model_probability":proba,"qualification":base})),
   _=>Ok(json!({"disposition":"deopt","qualification":base}))
  }
 }
}
#[cfg(test)] pub const QUERY:&str=r#"{"text":"garden flower soil seed"}"#;
#[cfg(test)] pub const FIXTURE:&str=r#"{"labels":["garden","music"],"witnesses":[{"text":"garden flower soil seed","class":0},{"text":"music melody piano chord","class":1},{"text":"garden flower soil water","class":0},{"text":"music melody piano note","class":1},{"text":"garden flower soil pot","class":0},{"text":"music melody piano rhythm","class":1},{"text":"garden flower soil leaf","class":0},{"text":"music melody piano sound","class":1},{"text":"garden flower soil vine","class":0},{"text":"music melody piano tune","class":1},{"text":"garden flower soil roots","class":0},{"text":"music melody piano song","class":1},{"text":"garden flower soil bloom","class":0},{"text":"music melody piano keys","class":1},{"text":"garden flower soil grow","class":0},{"text":"music melody piano tones","class":1}],"min_holdout_accuracy":0.5}"#;
#[cfg(test)] mod tests{use super::*;#[test] fn real_model_and_refusal(){let m=Model::fit(FIXTURE.as_bytes()).unwrap();assert!(m.holdout>=0.5);let a=m.invoke(QUERY.as_bytes()).unwrap();let b=m.invoke(br#"{"text":"music melody piano chord"}"#).unwrap();assert_eq!(a["label"],"garden");assert_eq!(b["label"],"music");assert!(m.invoke(br#"{"text":""}"#).is_err()); assert!(Model::fit(b"{}").is_err());}}
