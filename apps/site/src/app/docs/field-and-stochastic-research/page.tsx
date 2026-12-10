import type { Metadata } from "next";
import Link from "next/link";
import { MathLine } from "@/components/example-view";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { example } from "@/lib/capabilities";
import { repoFile } from "@/lib/links";

export const metadata: Metadata = {
  title: "Field theory and stochastic processes — Minerva Docs",
  description:
    "Explore a Lagrangian or stochastic equation with checked kernels, source functionals, correlations and densities. Includes chat questions and executable API examples.",
};

const sections = [
  ["quantization", "Canonical and path-integral quantization"],
  ["green-functions", "Green functions and photon conventions"],
  ["source-functionals", "Source functionals and correlations"],
  ["stochastic", "SDEs and probability densities"],
  ["evidence", "What the live research tests showed"],
] as const;

function CheckedExample({ id, rows }: { id: string; rows: string[] }) {
  const ex = example(id);
  const request = ex.input.find((line) => line.label === "Tool arguments")?.source;
  if (!request) throw new Error(`Missing checked API request for ${id}`);
  const outputs = rows.map((label) => {
    const row = ex.outputs.find(
      (item) => item.label === label || item.label.startsWith(label + " ("),
    );
    if (!row?.latex) throw new Error(`Missing checked row for ${id}: ${label}`);
    return row;
  });
  return (
    <details className="my-4 min-w-0 rounded-lg border border-rule bg-raised px-4 py-3 sm:px-5">
      <summary className="cursor-pointer font-medium">{ex.title}</summary>
      <p className="mt-4 text-sm text-muted">Authenticated compute API</p>
      <code className="break-all text-sm">POST /v1/compute/{ex.op.replaceAll("_", "-")}</code>
      <pre className="my-3 overflow-x-auto rounded border border-rule p-3 text-sm">
        {JSON.stringify(JSON.parse(request), null, 2)}
      </pre>
      <dl className="space-y-2">
        {outputs.map((out) => (
          <div key={out.label}>
            <dt className="text-sm text-muted">{out.label.replaceAll("_", " ")}</dt>
            <dd>
              <MathLine latex={out.latex!} />
            </dd>
          </div>
        ))}
      </dl>
      <h3 className="mt-4 text-sm font-medium">Checks and conditions</h3>
      <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-muted">
        {[...ex.checks, ...ex.notes].map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </details>
  );
}

function Question({ children }: { children: string }) {
  return (
    <blockquote className="my-4 border-l-2 border-rule pl-4 font-serif text-lg">
      {children}
    </blockquote>
  );
}

const sectionClass = "min-w-0 scroll-mt-6 space-y-3 border-t border-rule py-8";
const heading = "font-serif text-2xl tracking-tight sm:text-3xl";

export default function ResearchGuide() {
  return (
    <>
      <SiteHeader wide />
      <main className="mx-auto max-w-4xl px-5 pb-16 pt-12 sm:px-8">
        <Link href="/docs" className="text-sm text-muted underline hover:text-ink">
          Capability documentation
        </Link>
        <h1 className="mt-4 font-serif text-4xl tracking-tight sm:text-5xl">
          Field theory and stochastic processes
        </h1>
        <p className="mt-4 max-w-3xl text-lg text-muted">
          Start with the quantity you want to explore, choose the physical or probabilistic
          conventions, and ask Minerva to check one step. Open an example to see the JSON you can
          send to the API, the engine’s result and the conditions it used.
        </p>
        <nav aria-label="On this page" className="my-7 flex flex-wrap gap-x-5 gap-y-2 text-sm">
          {sections.map(([id, title]) => (
            <a className="underline hover:text-muted" key={id} href={`#${id}`}>
              {title}
            </a>
          ))}
        </nav>

        <section id="quantization" className={sectionClass}>
          <h2 className={heading}>{sections[0][1]}</h2>
          <p>
            Give <code>field_quantization</code> a real quadratic Lagrangian and identify each
            coordinate and velocity. You can also supply symmetric positive-definite mass and
            stiffness matrices. The canonical calculation gives momenta, the Hamiltonian, mode
            frequencies, ladder brackets and vacuum pairings. The Euclidean calculation inverts the
            quadratic action and checks the derivative jump that fixes the source normalization.
          </p>
          <Question>
            My oscillator has L = v² − 4q², v = dq/dt and ℏ = 1. Can we obtain its vacuum two-point
            function both ways and check the left and right derivatives at the source?
          </Question>
          <CheckedExample
            id="quadratic-action-to-hamiltonian"
            rows={["Canonical momentum p = M qdot", "Hamiltonian"]}
          />
          <CheckedExample
            id="oscillator-euclidean-junction"
            rows={[
              "Decaying time kernel",
              "Right derivative at coincidence (tau = 0+)",
              "Left derivative at coincidence (tau = 0-)",
              "Equal-time derivative jump",
            ]}
          />
          <p>
            To explore a free scalar field, select{" "}
            <code>system: &quot;scalar_field_mode&quot;</code> and enter the density in{" "}
            <code>lagrangian</code> using <code>phi</code>, <code>phidot</code> and the Cartesian
            gradient components <code>grad_x</code>, <code>grad_y</code>, <code>grad_z</code>.
            Choose a spatial dimension and momentum. The tool checks that the coefficients
            reconstruct the density before deriving the Fourier mode. General interacting continuum
            actions and constrained Hamiltonians lie outside this calculation.
          </p>
        </section>

        <section id="green-functions" className={sectionClass}>
          <h2 className={heading}>{sections[1][1]}</h2>
          <p>
            With <code>free_field_kernel</code>, specify the vacuum, field, mass, ordering and
            representation. At fixed spatial momentum you can compare Wightman, time-ordered,
            retarded and advanced kernels with the raw commutator and anticommutator. Inspect the
            two time branches and the coefficient of the delta source. The raw time-ordered vacuum
            expectation and the retarded response have different normalizations.
          </p>
          <Question>
            For a mass-2 free scalar at rest, which kernel has support before the insertion? How
            does the source change when I switch from retarded to time-ordered?
          </Question>
          <CheckedExample
            id="retarded-free-mode"
            rows={[
              "Scalar mode for t < 0",
              "Scalar mode for t > 0",
              "Scalar coefficient of delta(t) in the wave equation",
            ]}
          />
          <p>
            Choose <code>position_integral</code> for a distributional Fourier integral. For the
            massless scalar anticommutator the card also gives the Abel regulator and
            principal-value limit. For a photon commutator in Feynman gauge,{" "}
            <code>relative_to_scalar</code> checks the upper-index tensor against a scalar of
            matched normalization. The separate <code>covariant_inverse</code> observable checks an
            off-shell inverse and its longitudinal dependence for an explicit nonzero gauge
            parameter.
          </p>
          <CheckedExample
            id="relative-photon-commutator"
            rows={["Upper-index photon commutator relative to the scalar commutator"]}
          />
        </section>

        <section id="source-functionals" className={sectionClass}>
          <h2 className={heading}>{sections[2][1]}</h2>
          <p>
            Give <code>gaussian_functional</code> an explicit kernel with up to four components and
            exact rational entries. For a centered real boson its inverse is the covariance. Select{" "}
            <code>correlator</code> for the full expectation and <code>connected</code> for the
            cumulant. Repeated indices are separate insertions. Indices start at zero.
          </p>
          <Question>
            For a two-component Gaussian field, how much of a mixed fourth moment survives when we
            keep only the connected part?
          </Question>
          <CheckedExample
            id="finite-gaussian-quartic-moment"
            rows={["Covariance", "Full correlator"]}
          />
          <p>
            Change an off-diagonal entry and repeat the check. For paired Grassmann fields, set{" "}
            <code>statistics: &quot;fermion&quot;</code> and supply alternating field and
            barred-field insertions and try exchanging only the barred indices. The engine checks
            the sign using finite Grassmann integration. For a bosonic monomial interaction it can
            calculate first- and second-order coefficients with the vacuum normalization included.
            Continuum counterterms and general loop renormalization require further methods.
          </p>
          <p>
            For a perturbative calculation choose <code>action: &quot;perturbation&quot;</code>. Use{" "}
            <code>indices</code> for the observable insertions, <code>interaction</code> for the
            indices of a monomial and <code>order</code> for the expansion order. The weight is
            exp(−gV) with the monomial normalized as entered.
          </p>
        </section>

        <section id="stochastic" className={sectionClass}>
          <h2 className={heading}>{sections[3][1]}</h2>
          <p>
            For <code>stochastic_process</code>, name the drift, noise amplitude, initial law and
            state space. In an additive linear Itô process, <code>drift_linear</code> multiplies the
            state and <code>drift_offset</code> supplies the deterministic term. Declare an
            arbitrary time function in <code>time_functions</code> and name the parameter domains.
          </p>
          <Question>
            For dX = f(t) dt + ε dW on the real line with fixed X(0) = x₀, what density and
            connected two-time correlation follow? What changes if I use a real source?
          </Question>
          <CheckedExample
            id="additive-noise-law"
            rows={["mean", "covariance", "marginal_density", "gaussian_source_functional"]}
          />
          <p>
            The general law includes the transition and marginal distributions, both the full and
            connected two-time moments, and the path law on a finite time grid. A fixed starting
            point or zero-noise limit can produce a point mass. Select{" "}
            <code>source_convention: &quot;moment&quot;</code> for a real moment-generating source.
            A characteristic source uses an imaginary coupling. To project onto selected times,
            supply one real source weight per time using{" "}
            <code>action: &quot;characteristic&quot;</code>.
          </p>
          <p>
            For free isotropic diffusion, specify the dimension and the constant positive
            diffusivity D in the heat equation. The point-source kernel gives the spatial density
            per unit volume. Its radial density includes the spherical area factor and uses distance
            from the initial point. For a radial measurement about another origin, choose the
            displaced radial density. Its checks include the angular integral and the limit as the
            source approaches the origin.
          </p>
          <CheckedExample
            id="free-diffusion-kernel"
            rows={[
              "heat_kernel",
              "heat_kernel_mean_square_displacement",
              "heat_kernel_radial_density",
              "heat_kernel_displaced_radial_density",
            ]}
          />
          <p>
            Ask “Show the previous card” to inspect a single earlier field result again. You can use
            its rows and assumptions when you change the initial condition or pose a new question. A
            redisplayed row carries the evidence from the original calculation.
          </p>
          <CheckedExample id="stochastic-source-characteristic" rows={["joint_characteristic"]} />
          <p>
            For scalar state-dependent noise, choose <code>action: &quot;generator&quot;</code>,
            supply the full <code>drift</code> and <code>diffusion</code>, and state Itô or
            Stratonovich calculus. Compare the generator, its forward adjoint and the probability
            current. A general nonlinear density needs its own solution. For a constant two- or
            three-component linear system, choose <code>action: &quot;multivariate&quot;</code>. In{" "}
            <code>linear_system</code>, supply a drift matrix, noise covariance and initial data. A
            singular joint law can still have a characteristic function.
          </p>
        </section>

        <section id="evidence" className={sectionClass}>
          <h2 className={heading}>{sections[4][1]}</h2>
          <p>
            Researchers used local Qwen 4 to work through frozen Apollo exercises, picked their own
            follow-ups and independently checked the decisive steps. On the targeted free-field
            retest, both prompts reached a verified card. An earlier scalar reply reversed the sign
            when it timed out. The final authenticated-chat run returned both the normalized scalar
            distribution and the photon commutator with its correct metric sign. Each explanation
            completed and was stored with its checked card.
          </p>
          <p>
            A helicity scattering exercise identified a separate boundary. Given explicit spinors,
            the matrix tool can evaluate their rectangular bra–ket product and check its arithmetic.
            Constructing the spinors and the scattering amplitude from kinematics is a separate
            research step.
          </p>
          <p>
            On the three-dimensional diffusion exercise, the researcher asked for the heat kernel
            from a localized source. A checked card arrived in 49 seconds. The researcher then
            changed the starting distribution to test which displacement statements still held. In
            the scattering exercise the researcher supplied the normalized spinors and asked Minerva
            to check their overlap. A later turn verified its squared magnitude of 32 in 73 seconds.
          </p>
          <div className="flex flex-wrap gap-x-5 gap-y-2 text-sm">
            <a className="underline" href={repoFile("docs/field-and-stochastic-research.md")}>
              Researcher sessions, timings and limits
            </a>
            <a
              className="underline"
              href={repoFile("docs/benchmarks/apollo-cross-book-2026-12-09.md")}
            >
              Apollo pilot results by book
            </a>
            <a
              className="underline"
              href={repoFile("docs/benchmarks/researcher-retests-2026-12.md")}
            >
              Researcher-led retests by subject
            </a>
            <Link className="underline" href="/benchmarks">
              Benchmark methods
            </Link>
          </div>
        </section>
      </main>
      <SiteFooter wide />
    </>
  );
}
