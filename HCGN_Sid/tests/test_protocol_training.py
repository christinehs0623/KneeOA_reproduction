import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

import cv_protocol
import protocol_training as training
import split_data


def tiny_model(args=None):
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 5))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = tiny_model()

    def test_training_defaults_match_joint_configuration(self):
        import ast
        reference=Path(cv_protocol.load_protocol()['reference']).with_name('config.py')
        constants={}
        for node in ast.parse(reference.read_text()).body:
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                try: constants[node.targets[0].id]=ast.literal_eval(node.value)
                except (ValueError,TypeError):pass
        defaults=training.train_parser().parse_args([])
        for option,name in [('epochs','NUM_EPOCHS'),('batch_size','BATCH_SIZE'),('lr','LEARNING_RATE'),('weight_decay','WEIGHT_DECAY')]:
            self.assertEqual(getattr(defaults,option),constants[name])

    def test_negative_kappa_and_zero_scores_save_first_validation(self):
        best = {}
        metrics = dict(acc=0., f1=0., kappa=-.7)
        self.assertEqual(training.keep_validation_bests(self.root, self.model, metrics, 1, best, {}), ['acc','f1','kappa'])
        payload = torch.load(self.root/'best_kappa.pth', weights_only=True)
        self.assertEqual(payload['epoch'], 1)
        self.assertEqual(payload['validation']['kappa'], -.7)

    def test_later_worse_epochs_and_ties_preserve_separate_bests(self):
        best = {}
        for epoch, values in enumerate([(0.8, .7, .6), (.9, .6, .3), (.7, .8, .5), (.6, .6, .6)], 1):
            training.keep_validation_bests(self.root, self.model, dict(zip(['acc','f1','kappa'],values)), epoch, best, {})
        for name, epoch in [('acc',2),('f1',3),('kappa',1)]:
            self.assertEqual(torch.load(self.root/f'best_{name}.pth',weights_only=True)['epoch'], epoch)
        before = (self.root/'best_kappa.pth').read_bytes()
        training.keep_validation_bests(self.root,self.model,dict(acc=float('nan'),f1=None,kappa=float('nan')),5,best,{})
        self.assertEqual((self.root/'best_kappa.pth').read_bytes(),before)

    def test_resume_reproduces_uninterrupted_optimizer_scheduler_and_rng(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        x = torch.randn(20,3,4,4); y = torch.arange(20)%5
        data=TensorDataset(x,y); data.targets=y.tolist()
        config=dict(epochs=3,lr=.01,weight_decay=.0001)
        context={'fold':0,'protocol_sha256':'fixture'}
        def fresh():
            torch.manual_seed(42); np.random.seed(42); random.seed(42)
            model=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(48,12),torch.nn.Dropout(.25),torch.nn.ReLU(),torch.nn.Linear(12,5))
            return model,DataLoader(data,batch_size=5,shuffle=True),DataLoader(data,batch_size=5)
        baseline,train,val=fresh()
        training.fit_fold(baseline,train,val,self.root/'baseline',context,config,torch.device('cpu'))
        interrupted,train,val=fresh()
        original=training.run_epoch
        calls=0
        def stop_after_first(model,loader,criterion,device,optimizer=None):
            nonlocal calls
            if optimizer is not None:
                calls+=1
                if calls==2: raise RuntimeError('simulated interruption')
            return original(model,loader,criterion,device,optimizer)
        with patch.object(training,'run_epoch',stop_after_first):
            with self.assertRaisesRegex(RuntimeError,'simulated'):
                training.fit_fold(interrupted,train,val,self.root/'resumed',context,config,torch.device('cpu'))
        resumed,train,val=fresh()
        training.fit_fold(resumed,train,val,self.root/'resumed',context,config,torch.device('cpu'),resume=True)
        for name, tensor in baseline.state_dict().items():
            torch.testing.assert_close(tensor,resumed.state_dict()[name],rtol=0,atol=0)


class ProtocolTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        pool=[f'{patient}_{side}' for patient in range(10,20) for side in ('L','R')]
        test=['30_L','30_R']
        reference={'train':pool[:10], 'val':pool[10:]+['9491446_R'], 'test':test}
        rows=[[k,i%5] for i,k in enumerate(pool+test)]
        folds=[]
        for i in range(5):
            val=pool[i*4:(i+1)*4]
            folds.append({'fold':i,'val':val,'train':[k for k in pool if k not in val]})
        self.protocol=dict(version=1,n_folds=5,split_seed=42,reference_sha256=cv_protocol.digest(reference),
                           excluded_ids=['9491446_R'],ordered_eligible=rows,pool_ids=pool,test_ids=test,folds=folds)
        self.split=self.root/'splits.json';self.split.write_text(json.dumps(reference))
        self.folds=self.root/'cv_folds.json';self.folds.write_text(json.dumps(self.protocol))
        for module,name,path in [(cv_protocol,'SPLITS_PATH',self.split),(cv_protocol,'FOLDS_PATH',self.folds),
                                 (split_data,'SPLITS_PATH',self.split)]:
            mocked=patch.object(module,name,path);mocked.start();self.addCleanup(mocked.stop)
        self.images=self.root/'images'
        for i,(k,label) in enumerate(rows):
            folder_label=(label+1)%5 if i in (0,20) else label
            path=self.images/['train','val','test'][i%3]/str(folder_label)/(k+'.png')
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(4,4),(30+label*30,)*3).save(path)
        self.args=training.train_parser().parse_args(['--data_path',str(self.images),'--log_directory',str(self.root),
                    '--log_name','run','--epochs','1','--img_size','4','--batch_size','4','--device','cpu'])

    def test_patient_leakage_and_changed_test_set_are_rejected(self):
        broken=copy.deepcopy(self.protocol)
        broken['folds'][0]['val'][0]='19_R'
        with self.assertRaises(ValueError):cv_protocol.validate_protocol(broken,json.loads(self.split.read_text()))
        reference=json.loads(self.split.read_text());reference['test']=['31_L']
        with self.assertRaises(ValueError):cv_protocol.validate_protocol(self.protocol,reference)

    def test_normalization_reads_training_pixels_only(self):
        dataset=type('Pixels',(),{})()
        path=self.root/'white.png';Image.new('RGB',(4,4),'white').save(path)
        dataset.samples=[(str(path),0)];dataset.img_size=4
        normalized=training.normalization_from_training(dataset)
        self.assertEqual(normalized['mean'],[1.]*3)
        self.assertTrue(all(value>0 for value in normalized['std']))

    def test_joint_ground_truth_overrides_mislabeled_image_folders(self):
        sources=[self.images/name for name in ('train','val','test')]
        dataset=split_data.image_subset(sources,self.protocol['test_ids'],None,'test')
        self.assertEqual(dataset.targets,[1,1])
        corrections=training.apply_reference_labels(dataset,self.protocol['test_ids'],self.protocol)
        self.assertEqual(dataset.targets,[0,1])
        self.assertEqual(corrections,[dict(id='30_L',folder_label=1,reference_label=0)])

    def test_full_five_fold_train_save_load_and_test(self):
        with patch.object(training,'build_model',tiny_model):training.train(self.args)
        evaluate=training.evaluation_parser().parse_args(['--log_directory',str(self.root),'--log_name','run','--device','cpu'])
        summary=training.evaluate(evaluate,model_builder=tiny_model)
        self.assertEqual(len(summary['folds']),5)
        self.assertEqual(summary['test_knees'],2)
        self.assertTrue(all(row['selected_epoch']==1 for row in summary['folds']))
        self.assertTrue((self.root/'run/evaluation/kappa/predictions.csv').is_file())
        self.assertEqual(len(json.loads((self.root/'run/label_corrections.json').read_text())),2)
        for fold in self.protocol['folds']:
            saved=json.loads((self.root/f"run/fold_{fold['fold']}/split.json").read_text())
            self.assertEqual(saved['train'],fold['train']);self.assertEqual(saved['val'],fold['val'])
        # Partial/stale runs cannot quietly produce a four-fold comparison.
        (self.root/'run/fold_4/model/training_complete.json').unlink()
        with self.assertRaises(FileNotFoundError):training.evaluate(evaluate,model_builder=tiny_model)

    def test_fresh_run_refuses_to_overwrite_existing_results(self):
        (self.root/'run').mkdir()
        with self.assertRaises(FileExistsError):training.train(self.args)


if __name__=='__main__':unittest.main()
