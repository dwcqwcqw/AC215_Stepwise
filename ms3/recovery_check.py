"""Compare uninterrupted and checkpoint-resumed LoRA training, including dropout RNG."""
import json
from pathlib import Path
import tempfile


def check():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, Trainer, TrainingArguments, TrainerCallback, set_seed
    from .completion_loss import completion_loss

    class CompletionTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return completion_loss(model, inputs, return_outputs, num_items_in_batch)

    class StopAfterSave(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == 2:
                control.should_training_stop = True

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        set_seed(215)
        config = Qwen3_5TextConfig(vocab_size=97, hidden_size=64, intermediate_size=96,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8,
            layer_types=['linear_attention','full_attention'], max_position_embeddings=128,
            pad_token_id=0, eos_token_id=2)
        Qwen3_5ForCausalLM(config).save_pretrained(root/'base')
        generator = torch.Generator().manual_seed(216)
        rows=[]
        for _ in range(16):
            ids=torch.randint(3,97,(12,),generator=generator)
            labels=ids.clone();labels[:7]=-100
            rows.append({'input_ids':ids,'attention_mask':torch.ones_like(ids),'labels':labels})

        def trainer(name, stop=False):
            set_seed(215)
            model=Qwen3_5ForCausalLM.from_pretrained(root/'base')
            model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,lora_dropout=.1,
                target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            model.config.use_cache=False
            return CompletionTrainer(model=model,args=TrainingArguments(output_dir=str(root/name),
                max_steps=4,learning_rate=.001,per_device_train_batch_size=2,
                gradient_accumulation_steps=2,save_strategy='steps',save_steps=2,
                save_total_limit=1,logging_steps=1,report_to=[],use_cpu=True,
                seed=215,data_seed=215,disable_tqdm=True,dataloader_pin_memory=False,
                gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False}),
                train_dataset=rows,callbacks=[StopAfterSave()] if stop else [])

        full=trainer('full');full.train()
        partial=trainer('partial',True);partial.train()
        assert partial.state.global_step==2
        restored=trainer('restored');restored.train(resume_from_checkpoint=str(root/'partial'/'checkpoint-2'))
        assert restored.state.global_step==full.state.global_step==4
        assert restored.lr_scheduler.state_dict()==full.lr_scheduler.state_dict()
        expected_state=full.optimizer.state_dict()
        actual_state=restored.optimizer.state_dict()
        assert actual_state['param_groups']==expected_state['param_groups']
        for parameter,values in expected_state['state'].items():
            for key,value in values.items():
                actual=actual_state['state'][parameter][key]
                if isinstance(value,torch.Tensor):
                    torch.testing.assert_close(actual,value,rtol=1e-5,atol=1e-7)
                else:
                    assert actual==value
        for (name,expected),(_,actual) in zip(full.model.named_parameters(),restored.model.named_parameters()):
            if expected.requires_grad:
                torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-7,msg=name)
        return {'checkpoint_resume_lora_parameter_equivalence':'passed',
                'optimizer_scheduler_and_dropout_rng_restored':'passed','final_global_step':4}


if __name__=='__main__':
    print(json.dumps(check()))
