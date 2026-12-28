"""Runtime model extension for ID-V2V (Wan2.1 I2V-14B + VACE-14B fused fine-tune).

The fused checkpoint has patch_embedding in_dim=36 (I2V concat input) AND
vace_patch_embedding/vace_blocks (96-channel VACE context). Core ComfyUI can
represent either half but not both:
  - comfy.ldm.wan.model.VaceWanModel hardcodes model_type='t2v' (no img_emb,
    no k_img/v_img -> clip_fea is dropped, i2v cross-attn weights unloadable)
  - WanModel(model_type='i2v') has no VACE modules.

IdV2VWanModel = WanModel(model_type='i2v') + the VACE additions, with the
vace blocks receiving the TEXT-ONLY context slice (the img_emb CLIP tokens
prepended for the main blocks are stripped), matching diffsynth's
wan_video_new_multiVace_svi.py lines 1360-1366.

Registration: a supported_models config that matches ONLY
{image_model: wan2.1, model_type: vace, in_dim: 36} is inserted into
comfy.supported_models.models BEFORE the stock WAN21_Vace entry. Detection
(comfy/model_detection.py wan branch) maps the fused state dict to exactly
that config dict ('vace_patch_embedding.weight' forces model_type='vace'
before the img_emb check; in_dim comes from patch_embedding.weight.shape[1]),
and supported_models_base.BASE.matches() is a subset-equality check evaluated
in list order, so inserting before the stock entry (whose config lacks the
in_dim key and would otherwise also match) is sufficient and precise: no
other model produces model_type=='vace' with in_dim==36. This makes the
native "Load Diffusion Model" (UNETLoader) work with no custom loader node.
"""

import torch
import torch.nn as nn

import comfy.model_base
import comfy.supported_models
import comfy.ldm.wan.model as wan


class IdV2VWanModel(wan.WanModel):
    """WanModel in 'i2v' mode (img_emb + i2v cross-attn, in_dim=36) plus VACE."""

    def __init__(self,
                 model_type='vace',        # detection reports 'vace'; ignored, we force 'i2v'
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=36,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 flf_pos_embed_token_number=None,
                 image_model=None,
                 vace_layers=None,
                 vace_in_dim=None,
                 device=None,
                 dtype=None,
                 operations=None,
                 ):
        super().__init__(model_type='i2v', patch_size=patch_size, text_len=text_len, in_dim=in_dim,
                         dim=dim, ffn_dim=ffn_dim, freq_dim=freq_dim, text_dim=text_dim, out_dim=out_dim,
                         num_heads=num_heads, num_layers=num_layers, window_size=window_size,
                         qk_norm=qk_norm, cross_attn_norm=cross_attn_norm, eps=eps,
                         flf_pos_embed_token_number=flf_pos_embed_token_number, image_model=image_model,
                         device=device, dtype=dtype, operations=operations)
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}

        # VACE additions (mirrors comfy.ldm.wan.model.VaceWanModel.__init__).
        # The checkpoint's vace_blocks use plain (t2v-style) cross attention.
        if vace_layers is not None:
            self.vace_layers = vace_layers
            self.vace_in_dim = vace_in_dim
            self.vace_blocks = nn.ModuleList([
                wan.VaceWanAttentionBlock('t2v_cross_attn', self.dim, self.ffn_dim, self.num_heads,
                                          self.window_size, self.qk_norm, self.cross_attn_norm, self.eps,
                                          block_id=i, operation_settings=operation_settings)
                for i in range(self.vace_layers)
            ])
            # 14B: 40 layers / 8 vace blocks -> hints injected after blocks 0,5,...,35
            self.vace_layers_mapping = {i: n for n, i in enumerate(range(0, self.num_layers, self.num_layers // self.vace_layers))}
            self.vace_patch_embedding = operations.Conv3d(
                self.vace_in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size,
                device=device, dtype=torch.float32
            )

    def forward_orig(
        self,
        x,
        t,
        context,
        vace_context,
        vace_strength,
        clip_fea=None,
        freqs=None,
        transformer_options={},
        **kwargs,
    ):
        # Adapted verbatim from comfy.ldm.wan.model.VaceWanModel.forward_orig,
        # with two ID-V2V changes:
        #   (a) clip_fea flows through img_emb (exists because model_type='i2v')
        #       and is prepended to context for the MAIN blocks' i2v cross-attn;
        #   (b) the VACE blocks get the TEXT-ONLY slice of context (CLIP image
        #       tokens stripped), matching diffsynth.

        # embeddings
        x = self.patch_embedding(x.float()).to(x.dtype)
        grid_sizes = x.shape[2:]
        transformer_options["grid_sizes"] = grid_sizes
        x = x.flatten(2).transpose(1, 2)

        # time embeddings
        e = self.time_embedding(
            wan.sinusoidal_embedding_1d(self.freq_dim, t).to(dtype=x[0].dtype))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # context
        context = self.text_embedding(context)

        context_img_len = None
        if clip_fea is None and self.img_emb is not None:
            # Reference ID-V2V always supplies CLIP tokens from the stylized
            # first frame. Without this fallback, context_img_len stays None and
            # WanI2VCrossAttention slices context[:, :None] / context[:, None:],
            # feeding the FULL text context to the trained image branch.
            # diffsynth's no-clip fallback substitutes zeros(1, 257, 1280)
            # (wan_video_new_multiVace_svi.py), zeroing the img branch instead.
            clip_fea = torch.zeros((x.shape[0], 257, 1280), device=x.device, dtype=x.dtype)
        if clip_fea is not None:
            if self.img_emb is not None:
                context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
                context = torch.concat([context_clip, context], dim=1)
            context_img_len = clip_fea.shape[-2]

        # text-only context for the VACE blocks (strip prepended CLIP tokens)
        if context_img_len is not None:
            context_txt = context[:, context_img_len:]
        else:
            context_txt = context

        orig_shape = list(vace_context.shape)
        vace_context = vace_context.movedim(0, 1).reshape([-1] + orig_shape[2:])
        c = self.vace_patch_embedding(vace_context.float()).to(vace_context.dtype)
        c = c.flatten(2).transpose(1, 2)
        c = list(c.split(orig_shape[0], dim=0))

        # arguments
        x_orig = x

        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "double"
        for i, block in enumerate(self.blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    out = {}
                    out["img"] = block(args["img"], context=args["txt"], e=args["vec"], freqs=args["pe"], context_img_len=context_img_len, transformer_options=args["transformer_options"])
                    return out
                out = blocks_replace[("double_block", i)]({"img": x, "txt": context, "vec": e0, "pe": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})
                x = out["img"]
            else:
                x = block(x, e=e0, freqs=freqs, context=context, context_img_len=context_img_len, transformer_options=transformer_options)

            ii = self.vace_layers_mapping.get(i, None)
            if ii is not None:
                for iii in range(len(c)):
                    # t2v-style cross attn: attends to the full passed context,
                    # so context must be the text-only slice here.
                    c_skip, c[iii] = self.vace_blocks[ii](c[iii], x=x_orig, e=e0, freqs=freqs, context=context_txt, context_img_len=0, transformer_options=transformer_options)
                    x += c_skip * vace_strength[iii]
                del c_skip
        # head
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return x


class WAN21_IDV2V(comfy.model_base.WAN21_Vace):
    """model_base wrapper: WAN21_Vace conditioning handling, i2v semantics.

    Inherits (verified against installed core):
      - WAN21.concat_cond: concat_latent_image (16ch) + concat_mask (4ch)
        appended to the 16 noise channels -> 36ch DiT input. image_to_video=True
        makes the mask path active (extra_channels == 20).
      - WAN21.extra_conds: clip_vision_output -> out['clip_fea'] (penultimate
        hidden states).
      - WAN21_Vace.extra_conds: vace_frames/vace_mask -> out['vace_context']
        (per-condition cat of 32 video + 64 mask channels, video channels run
        through process_latent_in), vace_strength -> out['vace_strength'].
    Only the diffusion model class is swapped.
    """

    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, image_to_video=True, device=None):
        comfy.model_base.BaseModel.__init__(self, model_config, model_type, device=device, unet_model=IdV2VWanModel)
        self.image_to_video = image_to_video


class IDV2V(comfy.supported_models.WAN21_Vace):
    """supported_models config matching ONLY the fused ID-V2V checkpoint.

    Detection of the fused state dict yields model_type='vace' (forced by the
    presence of vace_patch_embedding.weight, before the img_emb/i2v check) with
    in_dim=36 (patch_embedding.weight.shape[1]). Stock VACE checkpoints have
    in_dim=16, stock I2V has no vace keys, so this subset-match is unique.
    """

    unet_config = {
        "image_model": "wan2.1",
        "model_type": "vace",
        "in_dim": 36,
    }

    # ID-V2V inference recipe: flow-match sigma_shift=5.0 (their infer.sh)
    sampling_settings = {
        "shift": 5.0,
    }

    def get_model(self, state_dict, prefix="", device=None):
        return WAN21_IDV2V(self, image_to_video=True, device=device)


def register_idv2v():
    """Insert the IDV2V config before the stock WAN21_Vace entry. Idempotent.

    model_detection.model_config_from_unet_config iterates
    comfy.supported_models.models in order and returns the first
    ``matches()`` hit; the stock WAN21_Vace config (no in_dim key) would also
    match the fused checkpoint, so ours must come first. Safe on ComfyUI
    custom-node reload: any previously registered instance of this config
    (identified by class name, since reload recreates the class object) is
    removed before inserting.
    """
    models = comfy.supported_models.models
    models[:] = [m for m in models if getattr(m, "__name__", None) != IDV2V.__name__]
    try:
        idx = models.index(comfy.supported_models.WAN21_Vace)
    except ValueError:
        idx = 0
    models.insert(idx, IDV2V)
    print("[Syntax Nodes] IDV2V: registered fused Wan2.1 I2V+VACE (in_dim=36) model config "
          f"at supported_models index {idx}")
