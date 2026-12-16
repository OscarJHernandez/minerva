"""Report models of the finite-group tool (what the card draws and the model reads)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..models import Status


class ElementRow(BaseModel):
    index: int
    label: str  # how the group's own notation writes it: "r^2", "s r", "3", "i", a cycle product
    cycles: str  # the permutation, 1-based cycle notation ("e" for the identity)
    order: int


class GroupInfo(BaseModel):
    name: str
    name_latex: str
    order: int
    degree: int  # number of points the permutations act on
    convention: str = ""  # how the notation is read, stated every time
    abelian: bool
    cyclic: bool
    exponent: int
    generators: list[str] = Field(default_factory=list)  # labels
    identified_as: str | None = None  # for a group given by generators
    elements: list[ElementRow] = Field(
        default_factory=list
    )  # every element, up to MAX_LISTED_ELEMENTS


class SubRow(BaseModel):
    """One subgroup, or one conjugacy class of subgroups (then `conjugates` > 1)."""

    id: str  # "H1", ...
    order: int
    index: int
    conjugates: int = 1  # how many subgroups are conjugate to it (a normal one has 1)
    normal: bool
    cyclic: bool
    abelian: bool
    name: str  # "C_2", "V_4 = C_2 x C_2", "order 12, not identified"
    generators: list[str] = Field(default_factory=list)
    elements: list[str] = Field(default_factory=list)  # every element, up to 24


class ClassRow(BaseModel):
    size: int
    order: int  # order of its elements
    representative: str
    members: list[str] = Field(default_factory=list)  # up to 12 members


class OrderCount(BaseModel):
    order: int
    count: int


class QuotientRow(BaseModel):
    normal_id: str
    normal_name: str
    normal_order: int
    quotient_order: int
    quotient_name: str
    abelian: bool


class CompositionStep(BaseModel):
    name: str  # the subgroup in the chain
    order: int
    generators: list[str] = Field(default_factory=list)
    factor: str = ""  # the simple factor below it ("C_2", "A_5")


class Describe(BaseModel):
    order_counts: list[OrderCount] = Field(default_factory=list)
    classes: list[ClassRow] = Field(default_factory=list)
    center: SubRow | None = None
    derived: SubRow | None = None
    subgroup_classes: list[SubRow] = Field(default_factory=list)  # shown rows (capped)
    subgroup_total: int | None = None  # every subgroup, None when not enumerated
    subgroup_class_total: int | None = None
    subgroup_counts_by_order: list[OrderCount] = Field(default_factory=list)
    subgroups_note: str = ""
    normal_subgroups: list[SubRow] = Field(default_factory=list)
    quotients: list[QuotientRow] = Field(default_factory=list)
    simple: bool = False
    solvable: bool = False
    composition_series: list[CompositionStep] = Field(default_factory=list)
    composition_factors: list[str] = Field(default_factory=list)
    derived_series: list[str] = Field(default_factory=list)


class Witness(BaseModel):
    g: str
    h: str
    conjugate: str  # g h g^-1, outside the subgroup


class QuotientInfo(BaseModel):
    order: int
    name: str
    abelian: bool
    coset_labels: list[str] = Field(default_factory=list)  # a representative of each coset
    table: list[list[int]] = Field(
        default_factory=list
    )  # product of cosets i and j is coset table[i][j]


class SubgroupSection(BaseModel):
    subgroup: SubRow
    left_cosets: list[list[str]] = Field(default_factory=list)  # g H
    right_cosets: list[list[str]] = Field(default_factory=list)  # H g
    cosets_shown: int = 0
    normal: bool
    witness: Witness | None = None
    conjugation_note: str = ""  # why it is normal: g H g^-1 = H for every generator g
    normaliser: SubRow | None = None
    centraliser: SubRow | None = None
    quotient: QuotientInfo | None = None


class TableSection(BaseModel):
    labels: list[str] = Field(default_factory=list)  # rows and columns, in the displayed order
    rows: list[list[int]] = Field(
        default_factory=list
    )  # entry [i][j] = index (into labels) of label_i * label_j
    shade: list[int] = Field(default_factory=list)  # coset number of each labelled element
    subgroup: str | None = None
    convention: str = ""
    note: str = ""


class GraphNode(BaseModel):
    label: str
    x: float
    y: float
    coset: int = 0


class GraphEdge(BaseModel):
    source: int
    target: int
    generator: int  # index into `generators`
    directed: bool


class GraphSection(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    generators: list[str] = Field(default_factory=list)
    subgroup: str | None = None
    convention: str = ""
    note: str = ""


class MapRow(BaseModel):
    source: str
    target: str


class CosetImage(BaseModel):
    coset: list[str]
    image: str


class HomSection(BaseModel):
    kind: str  # "isomorphism" or "map"
    isomorphic: bool | None = None
    differing_invariant: str | None = None
    invariants: list[dict[str, str]] = Field(default_factory=list)  # name, group, target
    well_defined: bool | None = None
    failing_pair: list[str] = Field(default_factory=list)  # a, b, f(ab), f(a)f(b)
    failing_detail: str = ""
    mapping: list[MapRow] = Field(default_factory=list)
    generator_images: list[MapRow] = Field(default_factory=list)
    kernel: SubRow | None = None
    image: SubRow | None = None
    injective: bool | None = None
    surjective: bool | None = None
    kernel_cosets: list[CosetImage] = Field(default_factory=list)
    quotient_name: str = ""
    image_name: str = ""
    first_iso_ok: bool | None = None
    first_iso_note: str = ""


class OrbitRow(BaseModel):
    points: list[str]
    size: int
    representative: str
    stabiliser_order: int
    product: int  # size * stabiliser order
    stabiliser_generators: list[str] = Field(default_factory=list)
    stabiliser_elements: list[str] = Field(default_factory=list)


class FixedRow(BaseModel):
    representative: str
    class_size: int
    cycle_type: str
    fixed_points: int
    colourings: int | None = None  # k^(cycles), for a colouring count


class BurnsideSection(BaseModel):
    count: int
    colours: int
    sum_of_fixed: int
    brute_force: int | None = None
    brute_force_note: str = ""


class ActionSection(BaseModel):
    kind: str
    description: str
    point_labels: list[str] = Field(default_factory=list)
    group_order: int
    orbits: list[OrbitRow] = Field(default_factory=list)
    orbit_count: int
    fixed_by_class: list[FixedRow] = Field(default_factory=list)
    average_fixed: str = ""  # sum over G of fixed points / |G|
    burnside: BurnsideSection | None = None
    note: str = ""


class SylowPrime(BaseModel):
    p: int
    exponent: int
    p_part: int
    m: int  # |G| = p_part * m
    allowed: list[int]  # divisors of m that are 1 mod p
    count: int
    normal: bool
    generators: list[str] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)


class SylowSection(BaseModel):
    order: int
    primes: list[SylowPrime] = Field(default_factory=list)


class OrderStep(BaseModel):
    text: str
    kind: str  # "derived" (a theorem applied, named) or "looked up"
    source: str = ""


class OrderSection(BaseModel):
    n: int
    factorisation: str
    number_of_groups: int
    number_source: str
    abelian_count: int
    steps: list[OrderStep] = Field(default_factory=list)
    conclusion: str = ""
    conclusion_kind: str = "looked up"
    groups: list[str] = Field(default_factory=list)  # named groups, when the derivation gives them
    primes: list[SylowPrime] = Field(default_factory=list)


class CheckRow(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class CharClassRow(BaseModel):
    representative: str
    cycles: str
    size: int
    order: int
    centraliser_order: int


class CharacterRow(BaseModel):
    name: str  # "chi_1" ...
    degree: int
    values: list[str] = Field(
        default_factory=list
    )  # LaTeX, one per class in the order of `classes`
    indicator: int  # Frobenius-Schur: 1 real, 0 complex, -1 quaternionic
    kind: str  # "real", "complex" or "quaternionic"


class DecompositionRow(BaseModel):
    character: str
    degree: int
    multiplicity: str


class DecompositionSection(BaseModel):
    source: str  # what was decomposed
    dimension: int
    values: list[int] = Field(default_factory=list)  # the character's value at each class
    is_character: bool = True
    rows: list[DecompositionRow] = Field(default_factory=list)  # nonzero inner products
    orbits: int | None = (
        None  # for a permutation representation: the orbit count, checked independently
    )


class CharacterSection(BaseModel):
    classes: list[CharClassRow] = Field(default_factory=list)
    characters: list[CharacterRow] = Field(default_factory=list)
    linear_characters: int = 0
    square_roots_of_identity: int = 0  # solutions of g^2 = e, counted independently
    decomposition: DecompositionSection | None = None
    note: str = ""


class GroupsReport(BaseModel):
    status: Status
    action: str = ""
    message: str = ""
    group: GroupInfo | None = None
    target: GroupInfo | None = None
    describe: Describe | None = None
    subgroup: SubgroupSection | None = None
    table: TableSection | None = None
    graph: GraphSection | None = None
    hom: HomSection | None = None
    action_section: ActionSection | None = None
    sylow: SylowSection | None = None
    characters: CharacterSection | None = None
    order_section: OrderSection | None = None
    checks: list[CheckRow] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    duration_ms: int = 0
