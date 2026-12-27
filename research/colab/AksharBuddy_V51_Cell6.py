"""CPU-only replay of the archived V5.1 candidate pool. No training or generation.
Colab: upload this script and the two inputs using the launcher. CLI: python script.py ZIP CSV"""
import io, re, json, hashlib, tempfile, zipfile, unicodedata, sys, shutil
from pathlib import Path
from functools import lru_cache
from collections import Counter
import pandas as pd
NAME='AksharBuddy_V51_Cell6_Evaluation'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(data):return hashlib.sha256(data).hexdigest()
def norm(x):
    s=unicodedata.normalize('NFC',str(x)).casefold().replace('़','')
    return ' '.join(''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s).split())
def plain(x):return ''.join(c for c in norm(x) if unicodedata.category(c)[0] in 'LMN')
def words(x):return tuple(re.findall(r"[a-z]+(?:['’][a-z]+)?|[\u0900-\u0963]+|\d+|[^\s]",norm(x)))
# Directional, auditable edit inventory. All other tokens must match in sequence.
# Matched tokens are used for validation only. The returned text is always an
# existing candidate verbatim or the exact source. No ID or reference in ranking.
EDITS={
'en':"""displays|shows
, as does|. so does
, whereas|. but
participate|take part
has been allotted|has been given
have been allotted|have been given
was allotted|was given
remains unavailable|is unavailable
will commence|will begin
effective|starting
was unable to|could not
were unable to|could not
prior to|before
subsequent to|after
in order to|to
is required to|must
are required to|must
is permissible to|is allowed to
utilize|use
successfully completed|managed to complete
vol unteer|volunteer
thr ough|through""",
'hi':"""प्रत्येक|हर
एवं|और
परंतु|लेकिन
किंतु|लेकिन
अथवा|या
केवल|सिर्फ
तिथि|तारीख
स्थान :|जगह :
से अधिक नहीं|से ज्यादा नहीं
शेष देय|बाकी देय
प्रा प्त|प्राप्त
स्व यंसेवक|स्वयंसेवक
आरंभ|शुरू
प्रारंभ|शुरू
अनिवार्य|जरूरी
आवश्यक|जरूरी
पूर्व|पहले
आगामी सप्ताह|अगले सप्ताह
निर्णय लिया|फैसला लिया
प्रतिकूल प्रभाव|बुरा असर
विभिन्न|कई
आवंटित किए गए|दिए गए
एकत्र करने|जुटाने
सहायता|मदद
मुख्य रूप से|ज्यादातर
प्रायः|अक्सर
अत्यधिक वर्षा|बहुत बारिश
वैधता आरंभ|वैधता शुरू""",
'mr':"""पेक्षा अधिक नसावी|पेक्षा जास्त नसावी
केवळ|फक्त
दिनांक|तारीख
अंतिम वैध दिवस|शेवटचा वैध दिवस
न झाल्यास|नसेल तर
स्व यंसेवक|स्वयंसेवक
पाहता येते|बघता येते
पाहता येतो|बघता येतो
पाहता येते|दिसते
दिसत असले तरी|दिसते . पण
आवश्यक|गरजेचे
बंधनकारक|गरजेचे
करण्याचा निर्णय घेतला|करण्याचे ठरवले
विविध|वेगवेगळ्या
भागांमध्ये|भागांत
छायाचित्रात|फोटोत
छायाप्रतीत|झेरॉक्समध्ये
पुढील|पुढच्या"""}
rules={l:[(words(a),words(b),a+' → '+b) for a,b in (line.split('|') for line in s.splitlines())] for l,s in EDITS.items()}
def trace(src,out,lang):
    x,y=words(src),words(out)
    @lru_cache(None)
    def align(i,j):
        if i==len(x) or j==len(y):return () if i==len(x) and j==len(y) else None
        if x[i]==y[j]:
            tail=align(i+1,j+1)
            if tail is not None:return tail
        for a,b,desc in rules[lang]:
            if x[i:i+len(a)]==a and y[j:j+len(b)]==b:
                tail=align(i+len(a),j+len(b))
                if tail is not None:return (desc,)+tail
        return None
    return align(0,0)
def signature(text):
    t=norm(text)
    def find(rx):return tuple(re.findall(rx,t))
    t=t.replace('शेष देय','बाकी देय').replace('प्रा प्त','प्राप्त').replace('thr ough','through')
    t=t.replace('न झाल्यास','नसेल तर').replace('was unable to','could not').replace('were unable to','could not')
    t=t.replace('प्रत्येक दौर','हर दौर').replace('पेक्षा अधिक','पेक्षा जास्त').replace('से अधिक','से ज्यादा')
    t=t.replace('अंतिम वैध दिवस','शेवटचा वैध दिवस').replace('effective','starting')
    return {
      'number_currency_order':find(r'[₹$%€]|\d+(?:[.,:/-]\d+)*'),
      'time_units':find(r'\b(?:am|pm|minutes?|hours?|days?|weeks?|months?|years?)\b|सुबह|शाम|रात्री|सकाळी|दोपहर|मिनट|मिनिटे|तास|घंटे'),
      'date_role':find(r'\b(?:from|through|till|until|starting|before|after)\b|शेवटचा वैध दिवस|अंतिम मान्य दिन|पासून|नंतर'),
      'negation':find(r"\b(?:no|never|not|neither|without|cannot|unable|unavailable)\b|n['’]t|नहीं|नाही|नसेल|नसावी|नसून|नव्ह|(?<!\S)न(?=\s)"),
      'condition':find(r'\b(?:if|unless|provided|unavailable)\b|की स्थिति में|यदि|अगर|उपलब्ध|नसेल तर|झाल्यास'),
      'quantifier':find(r'\b(?:each|every|all|only|at least|at most|exceed)\b|हर दौर|प्रत्येक|से ज्यादा|पेक्षा जास्त|से कम|पेक्षा कमी'),
      'payment':find(r'\b(?:paid|received|due|monthly|balance|refund)\b|प्राप्त राशि|बाकी देय|हर महीने|खरीद राशि|जमा|दरमहा'),
      'modality':find(r'\b(?:must|might|may|could|should)\b|शक्यता|संभावना|शायद|सकती है')}
def evaluate(src,y,lang,cos,prev_flags,beam):
    a,b=signature(src),signature(y)
    reasons=[k for k in a if a[k]!=b[k]]
    if prev_flags:reasons.append('cell5:'+prev_flags)
    if not plain(y):reasons.append('empty')
    if cos<.90:reasons.append('low_similarity')
    edits=trace(src,y,lang)
    if edits is None:reasons.append('unverified_edit')
    elif not edits or plain(src)==plain(y):reasons.append('original_or_cosmetic')
    if re.search(r'\.\s*(?:but does|as does)\b',norm(y)):reasons.append('fragment')
    # Conservative: keeping the original scores 0; an edit must have a positive margin.
    gain=min(3,len(edits or ()))
    score=round(gain + .12/beam - 5*(1-cos),6)
    if score<=0:reasons.append('no_gain')
    return {'approved':not reasons,'reasons':';'.join(reasons),'edits':';'.join(edits or ()),'score':score}
def csv(f):return pd.read_csv(f,encoding='utf-8-sig',keep_default_na=False)
def run(zipbytes,reviewbytes,output):
    with zipfile.ZipFile(io.BytesIO(zipbytes)) as z:
        check(z.testzip() is None,'Corrupt archive')
        def read(name):return csv(z.open(name+'.csv'))
        q=read('all_candidates');old=read('all_predictions')
        meta=json.loads(z.read('run.json'))
    check(meta['checkpoint']=='V5.1 Epoch 1' and meta['semantic_available'],'Need Cell 5 with semantic scores')
    check(len(q)==1801 and q.id.nunique()==225 and not q.duplicated(['id','prediction']).any(),'Unexpected candidate pool')
    check(q.cosine.between(-1.001,1.001).all(),'Invalid cosine')
    check((q.groupby('id').complex_text.nunique()==1).all(),'Inconsistent sources')
    check(set(q.language)==set(EDITS),'Language mismatch')
    evaluated=pd.DataFrame([evaluate(r.complex_text,r.prediction,r.language,r.cosine,r.flags,r.beam_index) for r in q.itertuples()])
    q=pd.concat([q,evaluated],axis=1)
    q['chosen']=False
    rows=[]
    for i,g in q.groupby('id',sort=False):
        r=g.iloc[0]
        good=g[g.approved].sort_values(['score','cosine','beam_index','prediction'],ascending=[False,False,True,True])
        if len(good):
            w=good.iloc[0];q.loc[w.name,'chosen']=True
            y=w.prediction;co=w.cosine;over=w.source_overlap;ed=w.edits
        else:y=r.complex_text;co=1.;over=1.;ed=''
        rows.append(dict(id=i,language=r.language,dataset=r.dataset,skill=r.skill,complex_text=r.complex_text,
            cell6=y,fallback=good.empty,source_overlap=over,cosine=co,edits=ed,approved_options=len(good)))
    # Selection is frozen before loading the review CSV and joining baseline results.
    result=pd.DataFrame(rows)
    g=old[old.method=='guarded'].set_index('id')
    check(len(g)==225 and g.index.is_unique and set(g.index)==set(result.id),'Guarded IDs mismatch')
    check((result.id.map(g.complex_text)==result.complex_text).all(),'Guarded input mismatch')
    result['guarded']=result.id.map(g.prediction)
    result['changed_vs_guarded']=result.guarded.ne(result.cell6)
    result['guarded_cosine']=result.id.map(g.cosine)
    result['guarded_overlap']=result.id.map(g.source_overlap)
    result['reference']=result.id.map(g.simple_text)
    def differences(x,y):
        a,b=signature(x),signature(y)
        return ';'.join(k for k in a if a[k]!=b[k])
    result['guarded_alerts']=[differences(r.complex_text,r.guarded) for r in result.itertuples()]
    result['cell6_alerts']=[differences(r.complex_text,r.cell6) for r in result.itertuples()]
    review=csv(io.BytesIO(reviewbytes))
    check(len(review)==16 and review.id.is_unique,'Expected 16 distinct review rows')
    reg=review.merge(result[['id','complex_text','guarded','cell6','fallback','edits','guarded_alerts','cell6_alerts']],on=['id','complex_text','guarded'],validate='one_to_one')
    check(len(reg)==16,'Review mismatches archived outputs')
    def outcome(r):
        if r.cell6==r.guarded:return 'repeated_error'
        if r.cell6==r.complex_text:return 'original_retained'
        if r.cell6==r.safer_candidate_or_original:return 'review_match_rewrite'
        return 'needs_manual_review'
    reg['result']=[outcome(r) for r in reg.itertuples()]
    reg['exact_review_match']=reg.cell6.eq(reg.safer_candidate_or_original)
    reg['guarded_blocked']=[not evaluate(r.complex_text,r.guarded,r.language,r.cosine,'',1)['approved'] for r in reg.itertuples()]
    summary=[]
    for group in ['overall','language','dataset','skill']:
        for label,df in ([('all',result)] if group=='overall' else result.groupby(group)):
            for k in ['guarded','cell6']:
                copy=pd.Series([plain(x)==plain(y) for x,y in zip(df.complex_text,df[k])],index=df.index)
                overlap=df.guarded_overlap if k=='guarded' else df.source_overlap
                near=(~copy)&(overlap>=.9)
                fb=df.id.map(g.fallback) if k=='guarded' else df.fallback
                summary.append(dict(group=group,label=label,method=k,n=len(df),copies=int(copy.sum()),
                    copy_pct=round(100*copy.mean(),2),near_only=int(near.sum()),rewrites=int((~copy).sum()),
                    fallbacks=int(fb.sum()),signature_alerts=int(df[k+'_alerts'].ne('').sum())))
    summary=pd.DataFrame(summary)
    assert not result.cell6_alerts.ne('').any()
    result['regression_case']=result.id.isin(reg.id)
    manual=result[~result.regression_case].copy()
    for k in ['meaning_correct','easier_to_read','preferred_output','notes']:manual[k]=''
    manual=manual.sort_values(['changed_vs_guarded','fallback'],ascending=[False,True])
    runinfo=dict(checkpoint=meta['checkpoint'],source_zip_sha256=digest(zipbytes),review_sha256=digest(reviewbytes),
        candidates=len(q),inputs=len(result),regression_results=reg.result.value_counts().to_dict(),
        exact_review_matches=int(reg.exact_review_match.sum()),previous_outputs_blocked=int(reg.guarded_blocked.sum()),
        validation_only=True,minimum_cosine=.90)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for name,t in [('summary',summary),('comparison',result),('regression_16',reg),('candidate_audit',q),
                       ('manual_review_209',manual),('additional_alerts',manual[manual.guarded_alerts.ne('')])]:
            z.writestr(name+'.csv',t.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('run.json',json.dumps(runinfo,indent=2,default=int))
        z.writestr('edit_inventory.json',json.dumps(EDITS,ensure_ascii=False,indent=2))
        z.writestr('README.txt',"""Development set only. These rules were designed after seeing errors in this pool.
The review CSV and references are used for reporting only. No new model generation.
A rewrite must preserve protected patterns, pass Cell 5 checks, reach cosine 0.90,
and be fully explainable by the directed edit inventory. All other edits are rejected.
Score rewards up to 3 matched edits plus a small within-search rank bonus, minus cosine distance penalty.
Rank is not model confidence. Original retained means abstention, not simplification.
Signature alerts are heuristic differences, not accuracy. Near-only excludes copies and uses Cell 5 overlap >=0.90.
Review the other 209 outputs manually. No independent test or production safety guarantee.
candidate_audit selected = old decoder, chosen = Cell 6. Original fallback has no chosen beam.""")
    raw=stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        check(z.testzip() is None and len(csv(z.open('regression_16.csv')))==16 and len(csv(z.open('candidate_audit.csv')))==1801,'ZIP check failed')
    path=Path(output)/(NAME+'.zip');path.write_bytes(raw)
    check(digest(path.read_bytes())==digest(raw),'Disk verification failed')
    print(summary[summary.group.isin(['overall','language'])].to_string(index=False))
    print('Regression results:',runinfo['regression_results'])
    print('Review matches:',runinfo['exact_review_matches'],'/16 | Previously problematic outputs blocked:',runinfo['previous_outputs_blocked'])
    print('Verified:',path)
    return path

if __name__=='__main__':
    if 'google.colab' in sys.modules:
        from google.colab import files
        items=globals().get('cell6_uploads',{})
        def get(suffix):
            matches=[v for k,v in items.items() if k.lower().endswith(suffix)]
            check(len(matches)==1,'Upload exactly one '+suffix+' file with this script.')
            return matches[0]
        dest=Path(tempfile.mkdtemp(prefix='ab6_',dir='/content'))
        cell6_zip=run(get('.zip'),get('.csv'),dest)
        drive=Path('/content/drive/MyDrive')
        if drive.is_dir():
            try:
                backup=drive/'AksharBuddy/IndicBART/V5_1/inference_evaluations'/dest.name
                backup.mkdir(parents=True,exist_ok=False)
                copied=Path(shutil.copyfile(cell6_zip,backup/cell6_zip.name))
                if digest(copied.read_bytes())!=digest(cell6_zip.read_bytes()):raise OSError('Backup checksum mismatch')
                print('Verified Drive backup:',copied)
            except OSError as e:print('Drive backup failed; local ZIP retained.',e)
        files.download(str(cell6_zip))
    else:
        run(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),Path.cwd())
