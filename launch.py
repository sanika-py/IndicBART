"""Opt-in process-local integration with sanika-py/AksharBuddy. No file edits."""
import os,sys,time,argparse
from pathlib import Path
from dataclasses import replace
from checkpoint import MODEL,LANG,verify,require
from guards import problems

def encode(tok,text,lang):
    return tok.encode(text,add_special_tokens=False)+[tok.convert_tokens_to_ids('</s>'),LANG[lang]]

def install(api):
    class V51(api.TextSimplifierService):
        def load(self):
            if self.is_loaded: return
            with self._load_lock:
                if self.is_loaded: return
                start=time.perf_counter()
                cfg=verify()
                import torch
                from transformers import AlbertTokenizer,MBartForConditionalGeneration
                tok=AlbertTokenizer.from_pretrained(str(MODEL),local_files_only=True,do_lower_case=False,keep_accents=True)
                require({l:tok.convert_tokens_to_ids('<2'+l+'>') for l in LANG}==LANG,'Wrong language IDs')
                device=api._select_device(self._device_preference)
                model=MBartForConditionalGeneration.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True)
                require(model.config.vocab_size>max(LANG.values()),'Wrong vocabulary')
                self.pad,self.bos,self.eos=[tok.convert_tokens_to_ids(k) for k in ('<pad>','<s>','</s>')]
                require(len({self.pad,self.bos,self.eos})==3 and tok.unk_token_id not in (self.pad,self.bos,self.eos),'Bad control IDs')
                self._device=device
                self._inference_config=cfg
                self._tokenizer=tok
                self._model=model.to(device).eval()
                self._load_time_seconds=time.perf_counter()-start

        def _count_input_tokens(self,segment,language):
            return len(encode(self._tokenizer,segment,language))

        def _generate_candidates(self,segment,language):
            import torch
            t=self._tokenizer
            ids=encode(t,segment,language)
            if len(ids)>256: return [(segment,True)]
            x=torch.tensor([ids],device=self._device)
            with torch.inference_mode():
                outputs=self._model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                    decoder_start_token_id=LANG[language],pad_token_id=self.pad,
                    eos_token_id=self.eos,bos_token_id=self.bos,
                    forced_bos_token_id=None,forced_eos_token_id=self.eos,
                    num_return_sequences=3,use_cache=True,return_dict_in_generate=False,
                    **self._inference_config['generation'])
            ans=[]
            for seq in outputs:
                tokens=seq.tolist()[1:]
                cut=self.eos not in tokens or tokens.index(self.eos)>=255
                text=api.clean_generated_text(t.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False))
                if not cut and not problems(segment,text,language): ans.append((text,False))
            return ans or [(segment,False)]

        def simplify(self,text,language='en'):
            r=super().simplify(text,language)
            if not r.changed: return r
            reasons=problems(text,r.simplified_text,language)
            if r.semantic_similarity is None: reasons.append('missing_similarity')
            if not reasons: return r
            return replace(r,simplified_text=text,changed=False,semantic_similarity=None,
                numbers_preserved=True,status='fallback',segments_accepted=0,
                segments_fallback=r.segments_total,fallback_reasons=sorted(set(reasons)))
    instance=V51(model_path=MODEL)
    instance.load()
    with api._service_lock:
        require(api._service_singleton is None,'Another model already active. Start a fresh process.')
        api._service_singleton=instance
    require(api.get_text_simplifier() is instance,'Unexpected backend service interface')
    return instance

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('backend',type=Path)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=5000)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    backend=args.backend.resolve()
    require((backend/'services/text_simplifier.py').is_file() and (backend/'app.py').is_file(),'Pass the AksharBuddy/backend directory')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',AKSHARBUDDY_MODEL_PATH=str(MODEL))
    sys.path.insert(0,str(backend))
    os.chdir(backend)
    from app import app
    from services import text_simplifier as api
    install(api)
    print('Loaded experimental V5.1 Epoch 1',flush=True)
    if args.check:
        samples={'en':'The meeting will commence on 15 January.',
                 'hi':'विद्यार्थियों को 30 मिनट पहले आना अनिवार्य है।',
                 'mr':'विद्यार्थ्यांनी 30 मिनिटे आधी येणे बंधनकारक आहे.'}
        with app.test_client() as client:
            for lang,text in samples.items():
                for path in ('/simplify','/api/simplify-text'):
                    r=client.post(path,json=dict(text=text,language=lang))
                    data=r.get_json(silent=True) or {}
                    print(path,lang,r.status_code,data,flush=True)
                    require(r.status_code==200 and data.get('model_version')=='5.1','Unexpected backend response')
                    require(data.get('numbers_preserved') is True,'Number regression')
                    if path=='/simplify':
                        require(bool(data.get('simplified_text','').strip()),'Empty output')
                        require('semantic_validator_unavailable' not in data.get('fallback_reasons',[]),'Cache MPNet locally')
        return
    app.run(host=args.host,port=args.port,debug=False,use_reloader=False)
if __name__=='__main__': main()
