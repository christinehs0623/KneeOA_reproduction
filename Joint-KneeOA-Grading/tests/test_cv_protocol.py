import ast
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
import cv_protocol

class SharedFoldTests(unittest.TestCase):
    def test_replay_exact_joint_patient_grouped_folds(self):
        protocol=cv_protocol.load_protocol()
        labels=dict(protocol['ordered_eligible']);pool=protocol['pool_ids']
        splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
        replay=splitter.split(np.array(pool),np.array([labels[k] for k in pool]),groups=np.array([k.rsplit('_',1)[0] for k in pool]))
        for fold,(train,val) in zip(protocol['folds'],replay):
            self.assertEqual(fold['train'],[pool[i] for i in train])
            self.assertEqual(fold['val'],[pool[i] for i in val])
        self.assertEqual(len(protocol['test_ids']),1794)
        self.assertEqual(len(protocol['pool_ids']),7158)

    def test_eligible_order_and_label_changes_are_rejected(self):
        protocol=cv_protocol.load_protocol()
        groups=[row[0] for row in protocol['ordered_eligible']]
        grades=[row[1] for row in protocol['ordered_eligible']]
        cv_protocol.validate_reference_rows(protocol,groups,grades)
        with self.assertRaises(ValueError):cv_protocol.validate_reference_rows(protocol,groups[::-1],grades[::-1])
        grades[0]=(grades[0]+1)%5
        with self.assertRaises(ValueError):cv_protocol.validate_reference_rows(protocol,groups,grades)

    def test_kl_validation_bests_are_preserved_for_each_fold(self):
        root=Path(cv_protocol.__file__).resolve().parent
        tree=ast.parse((root/'train_k_fold.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='save_best_models')
        namespace={'os':os,'np':np,'torch':torch,'json':json}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'save_best_models','exec'),namespace)
        with tempfile.TemporaryDirectory() as tmp:
            model=torch.nn.Linear(2,5)
            for fold in range(5):
                best={};avg={}
                namespace['save_best_models'](model,{'kl':dict(acc=.7,f1=.6,kappa=.5)},best,avg,tmp,fold,epoch=1,protocol_sha256='fixture')
                namespace['save_best_models'](model,{'kl':dict(acc=.6,f1=.5,kappa=.4)},best,avg,tmp,fold,epoch=2,protocol_sha256='fixture')
            for fold in range(1,6):
                for metric in ['acc','f1','kappa']:
                    self.assertTrue((Path(tmp)/f'best_model_kl_{metric}_fold{fold}.pth').exists())
                    metadata=json.loads((Path(tmp)/f'best_model_kl_{metric}_fold{fold}.pth.json').read_text())
                    self.assertEqual(metadata['epoch'],1)
                    self.assertEqual(metadata['fold'],fold-1)

class JointEvaluationProtocolTests(unittest.TestCase):
    def test_fold_specific_normalization_and_checkpoint_provenance(self):
        from types import SimpleNamespace
        root=Path(cv_protocol.__file__).resolve().parent
        tree=ast.parse((root/'inference_k_fold.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        loop=next(n for n in main.body if isinstance(n,ast.For) and 'range(config.K_FOLDS)' in ast.unparse(n.iter))
        start=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ckpt_name' for t in n.targets))
        end=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='test_loader' for t in n.targets))
        code=compile(ast.Module(body=loop.body[start:end+1],type_ignores=[]),'joint_evaluation_loader','exec')
        protocol=cv_protocol.load_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for fold in range(5):
                path=directory/f'best_model_kl_kappa_fold{fold+1}.pth'
                path.touch()
                metadata=dict(fold=fold,protocol_sha256=cv_protocol.digest(protocol),selection_metric='kappa')
                Path(str(path)+'.json').write_text(json.dumps(metadata))
                (directory/f'training_complete_fold{fold+1}.json').write_text(json.dumps(metadata))
                np.save(directory/f'mean_std_train_patches_fold{fold+1}.npy',[[.1*(fold+1)],[.2]])
                namespace=dict(fold=fold,metrics='kappa',model_directory=directory,protocol=protocol,
                    config=SimpleNamespace(H5_FILE='unused',BATCH_SIZE=16,NUM_WORKERS=0,PIN_MEMORY=False),
                    test_pids=protocol['test_ids'],os=os,Path=Path,json=json,np=np,digest=cv_protocol.digest,
                    create_transforms=lambda mean,std:(None,(mean.tolist(),std.tolist())),
                    KneeMILDataset=lambda path,ids,transform:dict(ids=ids,transform=transform),
                    DataLoader=lambda data,*args,**kwargs:data,mil_collate_fn=None)
                exec(code,namespace)
                self.assertEqual(namespace['test_loader']['ids'],protocol['test_ids'])
                self.assertAlmostEqual(namespace['test_loader']['transform'][0][0],.1*(fold+1))
            metadata['fold']=0
            Path(str(path)+'.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):exec(code,namespace)

if __name__=='__main__':unittest.main()
