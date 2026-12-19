// The tensor split's rules as data: how each block kind's weights divide over the shards (docs/design-model-parity.md,
// the block contract's split rules). A rule names a tensor by its suffix in a block kind, the axis it is cut on (rows
// or columns), and the unit its ranges follow: the shard's k-heads with their v-heads, kv-heads, q-heads, FFN columns.
// The engine (zero/mgpu/engine_tp_shard.h, Engine::T and tp_weight_share) turns a unit into the shard's ranges and its
// share of the weight; a tensor no rule names is whole on every shard. A new model's block kind adds its rules here,
// not an if-chain of names in its own file. Pure data, no GPU: tests/test_tp_rules.cpp.
#pragma once
#include <cstring>
#include <string>

namespace tp_rules {

// the block kinds a layer's weights belong to (a layer holds one mixer and the FFN kinds its model has)
enum class Block {
  DeltaNet,      // Qwen3.5 / 3.6 / 3.8 recurrent layers
  Attention,     // full attention, split by kv-head groups (or by q-head: ARC_TP_ATT_QSPLIT)
  InkAttention,    // Inkling 2's attention beside Attention's q / k / v / output: its gate, relative buckets, sinks,
                   // clips and K / V convolutions, by the same heads
  SparkAttention,  // Spark2.5's attention beside Attention's q / k / v / output: fused attn_qkv and head-wise gate
  SharedExpert,    // a MoE layer's shared expert, by its FFN columns where the split divides it
  DenseFfn,      // a dense model's FFN, by FFN columns
};

// the unit a rule's ranges follow, each as Engine::tp_runs makes it
enum class Unit {
  KQkv,     // DeltaNet's fused q | k | v channels: the shard's k-heads in q and k, then their v-heads
  VHeads,   // the shard's v-heads (the k-heads' readers), r-major; Rule::per values a head
  QHeads,   // the shard's q-heads, per values a head from the tensor's rows (attn_q: query and gate rows)
  KvHeads,  // the shard's kv-heads, head_dim values a head
  QCols,    // the shard's q-heads' columns of an output projection, head_dim values a head
  AttnQkv,  // fused attention [q | k | v], head_dim values a head (Spark2.5 attn_qkv)
  ShFfn,    // the shard's columns of the shared expert's FFN
  Ffn,      // the shard's FFN columns
};

// values a unit counts in a tensor: DeltaNet's state size, one, the head size; Inkling 2's taps of its short
// convolutions (a kv-head's rows of a conv projection)
enum class Per { One, State, Head, Conv };

struct Rule {
  Block block;
  const char* suffix;  // the tensor's name after "blk.N."
  bool cols;           // cut along the columns (an output projection) instead of the rows
  Unit unit;
  Per per;
  bool planned = true;  // counted in tp_weight_share (the memory plan's matrices; DeltaNet's 1-D ssm_a / dt never were)
};

// Qwen's rules, as the if-chain of Engine::T held them until 2026-12-18 (moved bit for bit), and Inkling 2's
inline constexpr Rule kRules[] = {
    {Block::DeltaNet, "attn_qkv.weight", false, Unit::KQkv, Per::State},
    {Block::DeltaNet, "ssm_conv1d.weight", false, Unit::KQkv, Per::State},
    {Block::DeltaNet, "attn_gate.weight", false, Unit::VHeads, Per::State},
    {Block::DeltaNet, "ssm_alpha.weight", false, Unit::VHeads, Per::One},
    {Block::DeltaNet, "ssm_beta.weight", false, Unit::VHeads, Per::One},
    {Block::DeltaNet, "ssm_a", true, Unit::VHeads, Per::One, false},
    {Block::DeltaNet, "ssm_dt.bias", true, Unit::VHeads, Per::One, false},
    {Block::DeltaNet, "ssm_out.weight", true, Unit::VHeads, Per::State},
    {Block::Attention, "attn_q.weight", false, Unit::QHeads, Per::One},
    {Block::Attention, "attn_k.weight", false, Unit::KvHeads, Per::Head},
    {Block::Attention, "attn_v.weight", false, Unit::KvHeads, Per::Head},
    {Block::Attention, "attn_output.weight", true, Unit::QCols, Per::Head},
    // (Inkling 2, 2026-12-18: rows by q-head, QHeads taking a head's rows from the tensor: attn_gate's head_dim,
    //  attn_rel's buckets, attn_sink_proj's and the clips' one ([128, 24], [16, 24]); the K / V conv projections'
    //  taps by kv-head, h NC + lag; the convs' weights ([taps, channels]) a row a channel, c = h head_dim + d)
    {Block::InkAttention, "attn_gate.weight", false, Unit::QHeads, Per::One},
    {Block::InkAttention, "attn_rel.weight", false, Unit::QHeads, Per::One},
    {Block::InkAttention, "attn_sink_proj.weight", false, Unit::QHeads, Per::One},
    {Block::InkAttention, "attn_k_conv_proj.weight", false, Unit::KvHeads, Per::Conv},
    {Block::InkAttention, "attn_v_conv_proj.weight", false, Unit::KvHeads, Per::Conv},
    {Block::InkAttention, "attn_k_conv.weight", false, Unit::KvHeads, Per::Head},
    {Block::InkAttention, "attn_v_conv.weight", false, Unit::KvHeads, Per::Head},
    {Block::InkAttention, "attn_q_clip.weight", false, Unit::QHeads, Per::One},
    {Block::InkAttention, "attn_rel_clip.weight", false, Unit::QHeads, Per::One},
    {Block::SparkAttention, "attn_qkv.weight", false, Unit::AttnQkv, Per::Head},
    {Block::SparkAttention, "attn_gate.weight", false, Unit::QHeads, Per::One},
    {Block::SharedExpert, "ffn_gate_shexp.weight", false, Unit::ShFfn, Per::One},
    {Block::SharedExpert, "ffn_up_shexp.weight", false, Unit::ShFfn, Per::One},
    {Block::SharedExpert, "ffn_down_shexp.weight", true, Unit::ShFfn, Per::One},
    {Block::DenseFfn, "ffn_gate.weight", false, Unit::Ffn, Per::One},
    {Block::DenseFfn, "ffn_up.weight", false, Unit::Ffn, Per::One},
    {Block::DenseFfn, "ffn_down.weight", true, Unit::Ffn, Per::One},
};

// the rule of block kind b for the tensor suffix s, or nullptr (the tensor is whole on every shard)
inline const Rule* find(Block b, const std::string& s) {
  for (const Rule& r : kRules)
    if (r.block == b && s == r.suffix) return &r;
  return nullptr;
}

}  // namespace tp_rules
