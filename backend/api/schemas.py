from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoadRequest(BaseModel):
    model_id: str = "Qwen/Qwen3-0.6B"
    device: str | None = Field(None, description="cuda | mps | cpu | auto")
    dtype: Literal["float32", "bfloat16", "float16"] | None = None
    revision: str | None = None
    seed: int = 0


class PromptInput(BaseModel):
    prompt: str = Field("", description="text prompt (ignored when token_ids is given)")
    token_ids: list[int] | None = Field(None, description="exact token ids, e.g. an Atlas firing context")
    add_special_tokens: bool = True


class InferenceRequest(PromptInput):
    position: int = -1
    top_k: int = Field(10, ge=1, le=200)
    layer_summary: bool = True
    top_neurons_per_layer: int = Field(8, ge=0, le=64)
    attention_layer: int | None = Field(None, description="if set, return that layer's per-head attention pattern")


class CaptureRequest(PromptInput):
    layer: int
    point: Literal["act", "gate_pre", "up"] = "act"
    neuron_start: int = 0
    neuron_count: int = Field(64, ge=1, le=2048)
    order: Literal["index", "max_abs"] = "index"


class InspectRequest(PromptInput):
    layer: int
    neuron: int
    position: int = -1
    top_n: int = Field(20, ge=1, le=200)
    include_weights: bool = True


class NeuronInterventionIn(BaseModel):
    layer: int
    neurons: list[int] = Field(..., min_length=1)
    op: Literal["zero", "scale", "negate", "set", "add"]
    value: float = 0.0
    positions: list[int] | None = None
    label: str = ""


class InterventionRequest(PromptInput):
    interventions: list[NeuronInterventionIn] = Field(..., min_length=1)
    position: int = -1
    top_k: int = Field(10, ge=1, le=200)
    target_tokens: list[str] = Field(default_factory=list,
                                     description="exact strings; each must encode to a single token (e.g. ' John')")
    seed: int = 0


class LogitLensRequest(BaseModel):
    kind: Literal["neuron", "residual", "vector"]
    layer: int | None = None
    neuron: int | None = None
    prompt: str | None = None
    position: int = -1
    vector: list[float] | None = None
    top_k: int = Field(20, ge=1, le=200)
    target_tokens: list[str] = Field(default_factory=list)


class NeuronSearchRequest(BaseModel):
    target: str = Field(..., description="exact single-token string, e.g. ' John'")
    sign: Literal["+", "-"] = "+"
    top: int = Field(30, ge=1, le=500)
    layers: list[int] | None = None


class ContextIn(BaseModel):
    label: str = ""
    prompt: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)


class Type1Request(BaseModel):
    layer: int
    neuron: int
    sign: Literal["+", "-"]
    contexts: list[ContextIn] = Field(..., min_length=2)
    n_controls: int = Field(20, ge=2, le=500)
    seed: int = 0


class Type1CandidatesRequest(BaseModel):
    contexts: list[ContextIn] = Field(..., min_length=2)
    sign: Literal["+", "-"] | None = None
    top: int = Field(25, ge=1, le=200)


class WeightEditRequest(BaseModel):
    kind: Literal["prune", "scale_output", "scale_input", "set_output", "add_direction"]
    layer: int
    neurons: list[int] = Field(..., min_length=1)
    params: dict = Field(default_factory=dict, description=(
        "scale_output/scale_input: {factor, which:[gate,up]}; set_output: {vector}; "
        "add_direction: {alpha, alpha_relative_to_norm, direction:{source:'token'|'neuron'|'vector', token|layer,neuron|vector}}"))


class WeightRevertRequest(BaseModel):
    edit_id: int | None = None
    all: bool = False


class ComparePrompt(BaseModel):
    prompt: str = Field(..., min_length=1)
    targets: list[str] = Field(default_factory=list)


class WeightCompareRequest(BaseModel):
    prompts: list[ComparePrompt] = Field(default_factory=list)
    top_k: int = Field(10, ge=1, le=100)
    n_heldout: int = Field(0, ge=0, le=40)


class WeightExportRequest(BaseModel):
    name: str = Field(..., pattern=r"^[A-Za-z0-9_.-]{1,64}$")


class JLensRequest(BaseModel):
    kind: Literal["neuron", "residual", "vector"]
    layer: int | None = None
    neuron: int | None = None
    prompt: str | None = None
    position: int = -1
    vector: list[float] | None = None
    top_k: int = Field(20, ge=1, le=200)
    target_tokens: list[str] = Field(default_factory=list)


class JShareRequest(BaseModel):
    layer: int
    neuron: int | None = None
    sign: Literal["+", "-"] = "+"
    vector: list[float] | None = None
    k: int = Field(25, ge=1, le=100)
    n_random: int = Field(256, ge=0, le=4096, description="random baseline size; the paper uses 2048")
    seed: int = 0


class JValidateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    layer: int
    target: str
    position: int = -1
    direction: Literal["token_jlens", "neuron"] = "token_jlens"
    neuron: int | None = None
    sign: Literal["+", "-"] = "+"
    eps_rel: list[float] | None = None


class TopicIn(BaseModel):
    label: str
    terms: list[str] = Field(..., min_length=1, description="search terms selecting topic documents in Pile-10k")
    words: list[str] = Field(..., min_length=1, description="concept words whose first tokens are measured")
    control_words: list[str] = Field(default_factory=list, description="other members of this topic's category (check 3)")


class Type3Request(BaseModel):
    layer: int
    neuron: int
    sign: Literal["+", "-"]
    topic_a: TopicIn
    topic_b: TopicIn
    max_topic_docs: int = Field(150, ge=5, le=150)
    n_ablate_docs: int = Field(40, ge=1, le=40)
    n_random_words: int = Field(200, ge=10, le=200)
    n_random_dirs: int = Field(20, ge=2, le=50)
    n_reference_docs: int = Field(200, ge=20, le=200)
    seed: int = 0


class Type2Request(BaseModel):
    layer: int
    neuron: int
    words_plus: list[str] | None = None
    words_minus: list[str] | None = None
    n_contexts: int = Field(12, ge=1, le=24)
    n_random_dirs: int = Field(20, ge=2, le=50)
    n_random_words: int = Field(200, ge=10, le=200)
    seed: int = 0


class ScanRequest(BaseModel):
    layers: list[int] = Field(..., min_length=1)
    top: int = Field(50, ge=1, le=500)


class CrossLayerRequest(BaseModel):
    word: str = Field(..., min_length=1, description="single-token concept word (leading space added)")
    prompts: list[str] | None = None
    strengths: list[float] | None = None
    n_random: int = Field(3, ge=1, le=20)
    seed: int = 0
    extra: dict[str, dict] | None = Field(None, description="extra signed neurons to sweep: {name: {layer, neuron, sign}}")
    ranks: dict[str, int] | None = Field(None, description="override C.2 rank thresholds (marks the run 'relaxed')")
    require_sign: bool = True
    require_gate: bool = True


class CrossLayerInspectRequest(BaseModel):
    prompt: str
    layer: int
    vector_layer: int
    vector_neuron: int
    sign: Literal["+", "-"] = "+"
    f: float = 0.25
    word: str | None = None


class ShrinkRequest(BaseModel):
    n_docs: int = Field(120, ge=4, le=400)
    seed: int = 0


class FacetsRequest(BaseModel):
    target: str
    controls: list[str] = Field(..., min_length=1)
    templates: list[str] | None = None
    n_random: int = Field(6, ge=2, le=20)
    seed: int = 0


class FactIn(BaseModel):
    prompts: list[str] = Field(..., min_length=1, description="phrasings; each must contain the subject string")
    subject: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1, description="expected answer (its first token is the recall criterion)")
    wrong_answer: str = Field(..., min_length=1, description="fixed wrong answer for the attribution gradient")
    made_up: list[str] | None = Field(None, description="made-up subjects; auto-generated with the same token structure if omitted")
    alternatives: list[str] = Field(default_factory=list)
    seed: int = 0


class RecallFlowRequest(FactIn):
    mlp_ranges: list[list[int]] | None = None


class RecallAttributeRequest(FactIn):
    positions: Literal["subject", "answer", "subject+answer", "all"] = "answer"
    layers: list[int] | None = None
    top: int = Field(300, ge=10, le=2000)


class RecallNeuron(BaseModel):
    layer: int
    neuron: int


class RecallRemovalRequest(FactIn):
    ranked: list[RecallNeuron] = Field(..., min_length=1)
    method: Literal["resample", "zero"] = "resample"
    positions: Literal["subject", "answer", "subject+answer", "all"] = "answer"
    steps: list[int] | None = None
    n_random: int = Field(5, ge=0, le=20)


class RecallRestoreRequest(FactIn):
    groups: dict[str, list[RecallNeuron]] = Field(..., min_length=1)
    method: Literal["resample", "zero"] = "resample"
    positions: Literal["subject", "answer", "subject+answer", "all"] = "answer"


class TokenCheckRequest(BaseModel):
    strings: list[str] = Field(default_factory=list, description="target strings exactly as typed")
    prompt: str | None = Field(None, description="if given, also return the model's top next-token predictions after it")
    top_k: int = Field(8, ge=1, le=30)
