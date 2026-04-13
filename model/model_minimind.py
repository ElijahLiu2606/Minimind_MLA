# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Config
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

from transformers import PretrainedConfig


class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"

    def __init__(
            self,
            dropout: float = 0.0,
            bos_token_id: int = 1,
            eos_token_id: int = 2,
            hidden_act: str = 'silu',
            hidden_size: int = 512,
            intermediate_size: int = None,
            max_position_embeddings: int = 32768,
            num_attention_heads: int = 8,
            num_hidden_layers: int = 8,
            num_key_value_heads: int = 2,
            vocab_size: int = 6400,
            rms_norm_eps: float = 1e-05,
            rope_theta: int = 1000000.0,
            inference_rope_scaling: bool = False,
            flash_attn: bool = True,
            
            # elijah
            use_mla: bool = False,
            use_dsa: bool = False,
            use_gated_attn: bool = False,
            q_lora_rank: int = 32,
            kv_lora_rank: int = 32,
            qk_nope_head_dim: int = 8,
            qk_rope_head_dim: int = 4,
            v_head_dim: int = 8,
            attn_impl: str = "absorb",
            
            

            ####################################################
            # Here are the specific configurations of MOE
            # When use_moe is false, the following is invalid
            ####################################################
            use_moe: bool = False,
            num_experts_per_tok: int = 2,
            n_routed_experts: int = 4,
            n_shared_experts: int = 1,
            scoring_func: str = 'softmax',
            aux_loss_alpha: float = 0.01,
            seq_aux: bool = True,
            norm_topk_prob: bool = True,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        # 外推长度 = factor * original_max_position_embeddings = 32768
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        self.flash_attn = flash_attn
        ####################################################
        # Here are the specific configurations of MOE
        # When use_moe is false, the following is invalid
        ####################################################
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = n_routed_experts  # 总的专家数量
        self.n_shared_experts = n_shared_experts  # 共享专家
        self.scoring_func = scoring_func  # 评分函数，默认为'softmax'
        self.aux_loss_alpha = aux_loss_alpha  # 辅助损失的alpha参数
        self.seq_aux = seq_aux  # 是否在序列级别上计算辅助损失
        self.norm_topk_prob = norm_topk_prob  # 是否标准化top-k概率


        # elijah
        self.use_mla = use_mla
        self.use_dsa = use_dsa
        self.use_gated_attn = use_gated_attn
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        # self.attn_impl = attn_impl




# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Model
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘


import math
import torch
import torch.nn.init as init
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, Tuple, List, Union
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        # 这里如果不写keepdim就会被压缩一个维度
        # 必须保证乘法为 [B, T, D] * [B * T * 1] 才能广播（因为Python默认右对齐广播）
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x):
        # .float()强制转为float32，避免输入为低精度（float16，bfloat16）导致数值不稳定
        # 这里一定不要忘记type_as(x)，因为之前强制转为高精度，这里需要转回去，保持混合精度训练一致并减少显存，也能避免避免后续 matmul 类型冲突
        return self.weight * self._norm(x.float()).type_as(x)
    
def precompute_freqs_cis(dim: int, end: int = int(32*1024), rope_base: float = 1e6, rope_scaling: Optional[dict] = None):
    # 这里写[: (dim // 2)]是避免dim为奇数时(torch.arange(0, dim, 2)多一维
    # 注意： dim为奇数时最后一维没办法构造一个旋转，所以就不旋转了，保留原值
    # 对应公式：omega ​= base**(-2i/d)
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0

    # orig_max------训练时的最大长度
    # factor--------扩展倍率
    # beta_fast-----高频边界
    # beta_slow-----低频边界
    # attn_factor---attn补偿（恢复放缩之后的attn的区分度）
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0)
        )

        # 当目前的序列长度超出训练长度时触发scaling
        if end / orig_max > 1.0:
            # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp

            # 整段代码最关键的一行
            # 用lambda函数缩短代码，实际上相当于一个函数
            # 输入beta，输出高低频的dim阈值 i, 注意i是beta的减函数
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))

            # 得出dim的上下界
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)

            # 这里max(high - low, 0.001)防止除0
            # 注意这里的思想是：
            # 小于low的极高频部分在训练时就已经aliasing了，所以不用修了
            # 而low,high之间是本来aliasing不严重，扩大序列长度可能导致aliasing变严重，需要小修一下
            # high以上的本来完全没有aliasing，但是扩大序列长度会导致aliasing，需要大修
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)

    # 生成pos索引  [0, 1, 2, ..., end-1]
    t = torch.arange(end, device=freqs.device)
    # 向量外积生成角度矩阵
    theta = torch.outer(t, freqs).float()   
    theta_cos = torch.cat([torch.cos(theta), torch.cos(theta)], dim=-1) * attn_factor
    theta_sin = torch.cat([torch.sin(theta), torch.sin(theta)], dim=-1) * attn_factor
    return theta_cos, theta_sin   # [S, d]


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # [B, S, H, d] * [S, d] 通过广播机制自动扩展为 [B, S, H, d]
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed  # [B, S, H, d], [B, S, Hk, d]

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # [B, S, H, D]
    batch, seq_len, num_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :].expand(batch, seq_len, num_kv_heads, n_rep, head_dim).reshape(batch, seq_len, num_kv_heads * n_rep, head_dim)
    )

class Attention(nn.Module):
    def __init__(self, args: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        assert args.num_attention_heads % self.num_key_value_heads == 0
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.hidden_size // self.n_local_heads
        self.q_proj = nn.Linear(args.hidden_size, self.n_local_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention") and args.flash_attn

    def forward(self, x: torch.Tensor, position_embedding: Tuple[torch.Tensor, torch.Tensor], past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]], use_cache=False, attn_mask: Optional[torch.Tensor]=None):
        batch_size, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)   # [B, S, D]
        xq = xq.view(batch_size, seq_len, self.n_local_heads, self.head_dim)  # [B, S, Hq, d]
        xk = xk.view(batch_size, seq_len, self.n_local_kv_heads, self.head_dim)  # [B, S, Hk, d]
        xv = xv.view(batch_size, seq_len, self.n_local_kv_heads, self.head_dim)  # [B, S, Hv, d]

        cos, sin = position_embedding  # [S, d]

        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)  # [B, S, H, d], [B, S, Hk, d]

        # kv_cache部分
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)  # [B, S_past + S, Hk, d]，在序列维度上拼接
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),  # [B, Hk, S_past + S, d] -> [B, H, S_past + S, d]
            repeat_kv(xv, self.n_rep).transpose(1, 2)
        )

        if self.flash and (seq_len > 1) and (past_key_value is None) and (attn_mask is None or torch.all(attn_mask == 1)):
            attn_dtype = xv.dtype
            xq = xq.to(attn_dtype)
            xk = xk.to(attn_dtype)
            xv = xv.to(attn_dtype)
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, S, D] @ [B, H, D, S_past + S] -> [B, H, S, S_past + S]
            scores[:, :, :, -seq_len:] += torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=scores.device), diagonal=1)  # 取最新的seq_len部分，添加上三角mask

            if attn_mask is not None:
                # 这里attn_mask的最后一维需要由调用方维护为S_past + S的长度，保证和scores的维度匹配
                extended_attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S_past + S]
                extended_attn_mask = (1.0 - extended_attn_mask) * -1e9  # 将attn_mask中为0的位置转换为一个很大的负数，softmax之后接近于0，达到mask的效果
                scores = scores + extended_attn_mask  # [B, H, S, S_past + S] + [B, 1, 1, S_past + S] -> [B, H, S, S_past + S]

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv  # [B, H, S, S_past + S] @ [B, H, S_past + S, d] -> [B, H, S, d]
        
        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)  # [B, S, H, d] -> [B, S, D]
        output = self.resid_dropout(output)
        return output, past_kv


class MLA(nn.Module):
    def __init__(self, args: MiniMindConfig):
        super().__init__()
        self.dim = args.hidden_size  # 隐藏维度
        self.n_heads = args.num_attention_heads
        self.head_dim = args.hidden_size // self.n_heads  
        self.n_local_heads = self.n_heads 
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim  # 位置无关的qk维度
        self.qk_rope_head_dim = args.qk_rope_head_dim  # 要做rope的qk维度
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim  # 拼接后的qk维度
        self.v_head_dim = args.v_head_dim  # v的维度
        # self.attn_impl = args.attn_impl  # 存kv或者压缩后的kv  直接改成只存压缩后的也就是MLA，不保留普通Attn接口了，普通Attn走attention函数

        if args.q_lora_rank == 0: # 如果不压缩
            self.wq = nn.Linear(self.dim, self.n_heads * self.qk_head_dim)
        else:
            self.wq_a = nn.Linear(self.dim, args.q_lora_rank)
            self.q_norm = RMSNorm(args.q_lora_rank)
            self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.qk_head_dim)
        self.wkv_a = nn.Linear(self.dim, args.kv_lora_rank + self.qk_rope_head_dim)
        self.kv_norm = RMSNorm(args.kv_lora_rank)
        self.wkv_b = nn.Linear(args.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        self.wo = nn.Linear(self.n_heads * self.v_head_dim, self.dim)
        self.softmax_scale = self.qk_head_dim ** -0.5
        rope_scaling = args.rope_scaling
        orig_max = args.max_position_embeddings
        factor = 1.0
        attn_factor = 1.0
        if rope_scaling is not None:
            orig_max, factor, _, _, attn_factor = (
                rope_scaling.get("original_max_position_embeddings", 2048),
                rope_scaling.get("factor", 16),
                rope_scaling.get("beta_fast", 32.0),
                rope_scaling.get("beta_slow", 1.0),
                rope_scaling.get("attention_factor", 1.0)
            )
        if args.max_position_embeddings >  orig_max:
            mscale = 0.1 * attn_factor * math.log(factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale
        
        # self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
        # self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)
        # 改成动态扩容
        self.register_buffer("kv_cache", torch.empty(0, 0, self.kv_lora_rank), persistent=False)
        self.register_buffer("pe_cache", torch.empty(0, 0, self.qk_rope_head_dim), persistent=False)
        
    def forward(self, x: torch.Tensor, position_embedding: Tuple[torch.Tensor, torch.Tensor], past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]], use_cache=False, attn_mask: Optional[torch.Tensor]=None):
        bsz, seqlen, _ = x.shape
        if past_key_value is None:
            start_pos = 0
        else:
            start_pos = past_key_value[0].size(1)
        end_pos = start_pos + seqlen
        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))  # [B, S, D] -> [B, S, D_lora] -> [B, S, H*d_qk]
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv_lora = self.wkv_a(x)  # [B, S, D] -> [B, S, D_kvlora]
        kv_nope_lora, k_pe = torch.split(kv_lora, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # kv_nope = self.wkv_b(kv_nope_lora)  # 在absorb分支用不到

        k_pe = k_pe.unsqueeze(2)  # [B, S, 1, d_qk_rope]
        cos, sin = position_embedding
        cos = cos[:, :self.qk_rope_head_dim]
        sin = sin[:, :self.qk_rope_head_dim]
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin)

        # 记得要做wkv_b和q的提前合并，合并后的q_nope_wkv_b @ kv_nope_lora就相当于q_nope @ k_nope
        wkv_b = self.wkv_b.weight
        wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)  # [H, d_qk_nope+d_v, D_kv_lora]
        q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
        kv = self.kv_norm(kv_nope_lora)
        pe = k_pe.squeeze(2)

        if use_cache:
            self._ensure_cache_capacity(bsz, end_pos, kv.device, kv.dtype)
            self.kv_cache[:bsz, start_pos:end_pos] = kv
            self.pe_cache[:bsz, start_pos:end_pos] = pe
            kv_for_attn = self.kv_cache[:bsz, :end_pos]
            pe_for_attn = self.pe_cache[:bsz, :end_pos]
        else:
            kv_for_attn = kv
            pe_for_attn = pe

        scores = (torch.einsum("bshc,btc->bsht", q_nope, kv_for_attn) + torch.einsum("bshr,btr->bsht", q_pe, pe_for_attn)) * self.softmax_scale

        causal_mask = torch.triu(torch.full((seqlen, seqlen), float("-inf"), device=scores.device), diagonal=1)
        scores[:, :, :, start_pos:end_pos] += causal_mask.unsqueeze(0).unsqueeze(2)

        # scores.shape = [B, S, H, T], T = S_past + S
        # mask.shape = [B, S_past + S], 0=mask, 1=pass
        if attn_mask is not None:
            extended_attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            extended_attn_mask = (1.0 - extended_attn_mask) * -1e9
            scores += extended_attn_mask
        
        scores = scores.softmax(dim=-1, dtype=torch.float32).type_as(x)
        x = torch.einsum("bsht,btc->bshc", scores, kv_for_attn)
        x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
        x = self.wo(x.flatten(2))   # [B, S, H, D] -> [B, S, H*D]
        present_key_value = None
        if use_cache:
            present_key_value = (
                self.kv_cache[:bsz, :end_pos],
                self.pe_cache[:bsz, :end_pos],
            )
        return x, present_key_value

    def _ensure_cache_capacity(self, batch_size, seq_len, device, dtype):
        need_new = (
            self.kv_cache.size(0) < batch_size
            or self.kv_cache.size(1) < seq_len
            or self.kv_cache.device != device
            or self.kv_cache.dtype != dtype
        )
        if need_new:
            new_batch = max(batch_size, self.kv_cache.size(0) if self.kv_cache.numel() > 0 else 0)
            new_seq = max(seq_len, self.kv_cache.size(1) if self.kv_cache.numel() > 0 else 0)
            self.kv_cache = torch.zeros(new_batch, new_seq, self.kv_lora_rank, device=device, dtype=dtype)
            self.pe_cache = torch.zeros(new_batch, new_seq, self.qk_rope_head_dim, device=device, dtype=dtype)

    def reset_cache(self):
        self.kv_cache.zero_()
        self.pe_cache.zero_()


class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        if config.intermediate_size is None:
            # *8/3是实践得出的较好的参数
            intermediate_size = int(config.hidden_size * 8 / 3)
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)  # 向下取整为64的倍数，保证在某些硬件上效率更高

        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))
    

class MoEGate(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok 
        self.n_routed_experts = config.n_routed_experts   # experts总数

        self.scoring_func = config.scoring_func   # 激活函数

        # 下面两个参数是为了避免模型持续只用固定的几个experts，添加load balancing loss
        self.alpha = config.aux_loss_alpha    # load balancing loss的权重系数，为0则相当于没有load balancing loss
        self.seq_aux = config.seq_aux   # bool变量，true是全局统计所有tokens分配到各个expert的比例，false是对每个batch的每个sequence单独算分配比例（保证长短句的影响力相同）

        self.norm_topk_prob = config.norm_topk_prob  # 是否对topk的softmax分数做norm
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        init.kaiming_uniform(self.weight, a=math.sqrt(5))
    
    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)  # 展平hidden_states
        logits = F.linear(hidden_states, self.weight, None)    # 计算每个token到每个expert的分数
        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        # 在[B*S, EXP]的最后一个维度上做topk，选出每个token的scores最高的k个experts
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        # 如果需要norm，就重新计算每个token的结果的weight的权重值
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        # 如果在训练并且使用load balancing loss
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)  # [B*S*k] --> [B, S*k]
            if self.seq_aux:   # 如果使用seq层的load balancing loss
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)  # [B*S, EXP] ---> [B, S, EXP]
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)   # [B, EXP]
                # 根据topk_idx的结果，在EXP维度的对应位置加1，得到形状为[B, EXP]的矩阵，再除以每个expert被选中次数的期望值，得到[B, EXP]，每个位置为实际选中次数/期望选中次数
                # in-place写法节约显存
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                    seq_len * aux_topk / self.n_routed_experts)   # seq_len * aux_topk / self.n_routed_experts就是每个expert被选中次数的期望值
                # 每句话每个专家的实际选中次数/期望选中次数[B, EXP]，乘每句话每个专家在所有token上的平均概率[B, EXP]，在EXP维度求和得每句话的均匀分布程度，求平均得到整体的均匀分布程度再乘系数
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha  
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts) # 记录整段数据里每个专家的被选中的one-hot矩阵[B*S*k，EXP]
                ce = mask_ce.float().mean(0)  # 求每个专家被选中的平均概率（topk截断前k个得出）
                Pi = scores_for_aux.mean(0)   # [B*S, EXP]在第一个维度取平均，得每个专家在所有token上的平均概率（softmax计算得出）
                fi = ce * self.n_routed_experts   # 完全平均的话应该是[1, 1, ..., 1]
                aux_loss = (Pi * fi).sum() * self.alpha
        # 在推理或者不使用load balancing loss
        else:
            aux_loss = scores.new_zeros(1).squeeze() # 制作一个和scores同device的[0]，再squeeze为scalar 0
        return topk_idx, topk_weight, aux_loss


class MoEFeedForward(nn.Module):
    def __init__(self, config:MiniMindConfig):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList([FeedForward(config) for _ in range(config.n_routed_experts)])
        self.gate = MoEGate(config)
        if config.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList([FeedForward(config) for _ in range(config.n_shared_experts)])

    def forward(self, x):
        identity = x
        orig_shape = x.shape
        bsz, seq_len, _ = x.shape  # [B, S, D]
        # 使用门控机制选择专家，forward(self, hidden_states)
        topk_idx, topk_weight, aux_loss = self.gate(x)
        x = x.view(-1, x.shape[-1])  # [B, S, D] ---> [B*S, D]
        flat_topk_idx = topk_idx.view(-1)  # 把topk_idx展平
        # 如果在训练
        if self.training:
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0) # topk
            y = torch.empty_like(x, dtype=x.dtype)
            for i, expert in enumerate(self.experts):
                expert_out = expert(x[flat_topk_idx == i])  # 用布尔索引取出全部要分配给expert i的x并输入，flat_topk_idx == i为true的x会被取出并输入
                if expert_out.shape[0] > 0: y[flat_topk_idx == i] = expert_out.to(y.dtype)  # 如果有输出的话就存入y的对应位置
                else: y[flat_topk_idx == i] = expert_out.to(y.dtype) + 0 * sum(p.sum() for p in expert.parameters())  # 把没有被分配到token的expert的参数求和乘0，这样数值为0但是可以参与梯度传播
            # 对专家输出加过加权求和，让y自动适配topk_weight的形状[B*S*k, D] ---> [B*S, k, D]，然后[B*S, k, D] * [B*S, k, 1]广播乘法，最后在第二个维度上求和[B*S, D]
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)  
            y = y.view(*orig_shape)  # [B*S, D] ---> [B, S, D]
        # 如果在推理
        else:
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape) # 调用infer函数并恢复形状
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity)  # 把共享专家的输出逐个加进去
        self.aux_loss = aux_loss # 保存load balancing loss
        return y

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        expert_cache = torch.zeros_like(x) # [B*S, D]
        idxs = flat_expert_indices.argsort()  # 计算experts需要计算的副本tokens索引（因为复制了k次）
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)  # 先计算每个expert分配到的tokens数量，再进行累加，得出每个expert分配到的tokens的索引的右边界
        token_idxs = idxs // self.config.num_experts_per_tok # 整除k得到experts需要计算的原tokens索引
        # 当tokens_per_expert = [6, 15, 20, 26]，tokens_per_expert.shape[0]即为专家数量（此时为4）
        # 且token_idxs = [3, 7, 19, 21, 24, 25,  4,  5,  6, 10, 11, 12...] 时
        # 意味token_idxs[:6] -> [3, 7, 19, 21, 24, 25]这6个位置属于专家0处理的token（每个token有可能被多个专家处理，这取决于num_experts_per_tok）
        # 接下来9个位置token_idxs[6:15] -> [4,  5,  6, 10, 11, 12...]属于专家1处理的token...依此类推
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue
            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx] # 第i个expert分配到的所有tokens的原idx [num_tokens_for_this_expert, ]
            expert_tokens = x[exp_token_idx]  # 取出第i个expert分配到的所有tokens
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])  # 输出乘对应权重  [N, D]
            # exp_token_idx.view(-1, 1).repeat(1, x.shape[-1])实现[N, ] ---> [N, 1] ---> [N, D]
            expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out) # 实现在对应位置把输出加进去

        return expert_cache


class MiniMindBlock(nn.Module):
    def __init__(self, layer_idx: int, config: MiniMindConfig):
        super().__init__()
        self.num_attn_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attn_heads
        if config.use_mla:
            self.self_attn = MLA(config)
        else:
            self.self_attn = Attention(config)
        
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MoEFeedForward(config)

    def forward(self, hidden_states, position_embedding, past_key_value=None, use_cache=False, attn_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(self.input_layernorm(hidden_states), position_embedding, past_key_value, use_cache, attn_mask)
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))
        return hidden_states, present_key_value

    def reset_cache(self):
        if hasattr(self.self_attn, "reset_cache"):
            self.self_attn.reset_cache()

        
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  # [B, S] ---> [B, S, D]
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(idx, config) for idx in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.hidden_size // config.num_attention_heads, end=config.max_position_embeddings , rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids: Optional[torch.Tensor]=None, attn_mask: Optional[torch.Tensor]=None, past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]=None, use_cache: bool=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, "layers"): past_key_values = None  # 如果传入的past_key_value不合法，弃用
        if use_cache and (past_key_values is None or past_key_values[0] is None):
            self.reset_cache()
        past_key_values = past_key_values or [None] * len(self.layers)   # 如果有past_key_value就用，没有就生成list of None填补
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0   # 取past_key_value中的seq_len，没有就填0

        hidden_states = self.dropout(self.embed_tokens(input_ids)) 

        # 取用最近的一个seq_length的position_embeddings
        position_embeddings = (
            self.freqs_cos[start_pos: start_pos + seq_length],
            self.freqs_sin[start_pos: start_pos + seq_length]
        )

        presents = []

        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            # forward(self, hidden_states, position_embedding, past_key_value=None, use_cache=False, attn_mask=None)
            # 这里每一层的qkv投影矩阵w不同，qkv也不同，所以需要每一层都传一遍position_embeddings来计算位置关系
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attn_mask=attn_mask
            )
            presents.append(present)
        
        hidden_states = self.norm(hidden_states)

        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MoEFeedForward)], hidden_states.new_zeros(1).squeeze())

        return hidden_states, presents, aux_loss

    def reset_cache(self):
        for layer in self.layers:
            layer.reset_cache()


class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # 把hidden_states映射回vocab空间
        self.model.embed_tokens.weight = self.lm_head.weight   # 让输入层和输出层权重共享

    def forward(
        self, input_ids: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None, past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False, logits_to_keep: Union[int, torch.Tensor] = 0, **args
    ):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids=input_ids,
            attn_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])  # 取序列中最后slice_indices个token计算logits

        loss = None
        # 如果正在训练  [A, B, C, D]预测[B, C, D, ?]
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()  # 取序列中除了最后一个的所有logits
            shift_labels = labels[..., 1:].contiguous()     # 取序列中除了第一个的所有label
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100) # cross_entropy要求输入[N, C], [N]，内部自动完成softmax + log + 取对应类别，这里会跳过值为-100的label

        # 使用HuggingFace标准输出容器类型CausalLMOutputWithPast
        output = CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
        output.aux_loss = aux_loss


        # 注册一下方便跑lm_eval
        from transformers import AutoConfig, AutoModelForCausalLM
        
        AutoConfig.register("minimind", MiniMindConfig)
        AutoModelForCausalLM.register(MiniMindConfig, MiniMindForCausalLM)


        return output
