import Link from "next/link";
import { Button } from "@/components/ui/button";
import {
  Download,
  Star,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Info,
  ExternalLink,
} from "lucide-react";

const accuracyRubric = [
  {
    stars: 5,
    label: "Perfect",
    icon: Star,
    color: "text-emerald-400",
    bg: "bg-emerald-500/10 border-emerald-500/20",
    desc: "The AI correctly identifies the fracture existence, the specific subtype (e.g., Spiral vs. Oblique), and the anatomical location.",
  },
  {
    stars: 4,
    label: "Clinically Acceptable",
    icon: CheckCircle2,
    color: "text-blue-400",
    bg: "bg-blue-500/10 border-blue-500/20",
    desc: 'Correct existence and general location, but misses a minor nuance (e.g., identifies "Distal Radius" but misses "Intra-articular extension").',
  },
  {
    stars: 3,
    label: "Partial Correctness",
    icon: Info,
    color: "text-yellow-400",
    bg: "bg-yellow-500/10 border-yellow-500/20",
    desc: 'Correctly identifies "Fracture Present," but misclassifies the type (e.g., calls a Spiral fracture an Oblique fracture).',
  },
  {
    stars: 2,
    label: "Significant Error",
    icon: AlertTriangle,
    color: "text-orange-400",
    bg: "bg-orange-500/10 border-orange-500/20",
    desc: "Misses a clear fracture (False Negative) or hallucinates a fracture in a healthy bone (False Positive).",
  },
  {
    stars: 1,
    label: "Critical Failure",
    icon: XCircle,
    color: "text-red-400",
    bg: "bg-red-500/10 border-red-500/20",
    desc: "Completely wrong diagnosis (e.g., wrong bone, wrong side, or nonsensical output).",
  },
];

const clarityRubric = [
  {
    stars: 5,
    label: "Empowering & Clear",
    icon: Star,
    color: "text-emerald-400",
    bg: "bg-emerald-500/10 border-emerald-500/20",
    desc: 'The AI translates jargon into plain English (e.g., "A twisting break" alongside "Spiral Fracture"). The tone is calm, and the "Recommended Actions" are actionable for a layperson.',
  },
  {
    stars: 4,
    label: "Good Translation",
    icon: CheckCircle2,
    color: "text-blue-400",
    bg: "bg-blue-500/10 border-blue-500/20",
    desc: 'Uses mostly simple language but leaves 1–2 medical terms undefined (e.g., uses "distal" or "comminuted" without context).',
  },
  {
    stars: 3,
    label: "Textbook Style",
    icon: Info,
    color: "text-yellow-400",
    bg: "bg-yellow-500/10 border-yellow-500/20",
    desc: 'The explanation is grammatically correct but reads like a medical report. Too dense for an average patient (e.g., "Disruption of the cortical margin at the diaphysis…").',
  },
  {
    stars: 2,
    label: "Confusing / Vague",
    icon: AlertTriangle,
    color: "text-orange-400",
    bg: "bg-orange-500/10 border-orange-500/20",
    desc: 'The language is generic (e.g., "Bone issue detected") or creates unnecessary anxiety without explaining why.',
  },
  {
    stars: 1,
    label: "Incomprehensible",
    icon: XCircle,
    color: "text-red-400",
    bg: "bg-red-500/10 border-red-500/20",
    desc: "The output looks like raw code, debug logs, or is written in a robotic, unnatural syntax.",
  },
];

const workflowSteps = [
  {
    step: 1,
    title: "Blind Diagnosis (The Control)",
    subtitle: "You will see the raw X-Ray image first.",
    bullets: [
      "Action: Please enter your diagnosis and recommended treatment in the text fields provided.",
      "Note: This establishes the ground truth before you see the AI's opinion.",
    ],
  },
  {
    step: 2,
    title: "Review AI Output",
    subtitle:
      'The form will then reveal the "System-Generated Diagnosis." This includes:',
    bullets: [
      'Prediction: The specific fracture type (e.g., "Spiral Fracture").',
      'Patient Translation: A plain-English description (e.g., "A twisting break").',
      "Technical Analysis: A description of visual features and attention regions.",
    ],
  },
  {
    step: 3,
    title: "Rate the System",
    subtitle:
      "You will answer two key questions using a 5-star scale. Please use the rubrics below to ensure consistency.",
    bullets: [],
  },
];

function StarDisplay({ count }: { count: number }) {
  return (
    <div className="flex gap-0.5">
      {Array.from({ length: 5 }).map((_, i) => (
        <Star
          key={i}
          className={`h-5 w-5 ${i < count ? "text-yellow-400 fill-yellow-400" : "text-slate-700 fill-slate-700"}`}
        />
      ))}
    </div>
  );
}

function RubricCard({ item }: { item: (typeof accuracyRubric)[number] }) {
  const Icon = item.icon;
  return (
    <div
      className={`flex gap-4 p-6 rounded-lg border ${item.bg} transition-all`}
    >
      <div className="flex-shrink-0 mt-0.5">
        <Icon className={`h-6 w-6 ${item.color}`} />
      </div>
      <div className="space-y-1.5 min-w-0">
        <div className="flex items-center gap-3 flex-wrap">
          <StarDisplay count={item.stars} />
          <span className={`font-bold text-base ${item.color}`}>
            {item.label}
          </span>
        </div>
        <p className="text-slate-300 text-base leading-relaxed">{item.desc}</p>
      </div>
    </div>
  );
}

export default function RubricPage() {
  return (
    <div className="flex flex-col min-h-screen bg-slate-950 text-slate-300">
      {/* Header */}
      <header className="relative px-6 lg:px-12 h-16 flex items-center justify-between border-b border-slate-800 bg-slate-950/90 backdrop-blur-sm sticky top-0 z-50">
        <Link href="/" className="flex items-center gap-2 font-bold text-slate-100 text-lg tracking-tight">
          <span className="text-teal-400 font-extrabold">FRAC</span>-MAS
        </Link>
        <nav className="hidden md:flex gap-6 text-sm text-slate-400 absolute left-1/2 -translate-x-1/2">
          <Link
            href="/#abstract"
            className="hover:text-slate-200 transition-colors"
          >
            Abstract
          </Link>
          <Link
            href="/#results"
            className="hover:text-slate-200 transition-colors"
          >
            Results
          </Link>
          <Link
            href="/rubric"
            className="text-teal-400 font-medium transition-colors"
          >
            Clinician Rubric
          </Link>
        </nav>
        <Link href="/diagnose">
          <Button
            size="sm"
            className="bg-teal-600 hover:bg-teal-700 text-white text-sm"
          >
            Live Demo <ExternalLink className="ml-1.5 h-3.5 w-3.5" />
          </Button>
        </Link>
      </header>

      <main className="flex-1">
        {/* Hero */}
        <section className="py-14 px-6 lg:px-12 border-b border-slate-800">
          <div className="max-w-7xl mx-auto">
            <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-6">
              <div className="space-y-3">
                <p className="text-sm lg:text-base font-bold tracking-widest uppercase text-teal-400">
                  Frac-MAS Evaluation Protocol · Technical Report
                </p>
                <h1 className="text-4xl md:text-5xl lg:text-6xl font-extrabold text-slate-100">
                  Clinician Evaluator Guide
                </h1>
                <p className="text-lg lg:text-xl text-slate-300 max-w-4xl leading-relaxed font-light">
                  Protocol for Assessing AI Diagnostic Accuracy &amp; Patient
                  Clarity. This rubric was distributed to clinicians
                  participating in the qualitative validation of{" "}
                  <span className="text-slate-200 font-semibold">Frac-MAS</span> —
                  the Multi-Agent Clinical Decision Support System.
                </p>
              </div>
              <a
                href="/Frac-MAS_Rubric.pdf"
                download="Frac-MAS_Rubric.pdf"
                className="flex-shrink-0"
              >
                <Button className="bg-teal-600 hover:bg-teal-700 text-white gap-2">
                  <Download className="h-4 w-4" /> Download PDF
                </Button>
              </a>
            </div>
          </div>
        </section>

        {/* Overview */}
        <section className="py-12 px-6 lg:px-12 border-b border-slate-800 bg-slate-900/30">
          <div className="max-w-7xl mx-auto space-y-6">
            <div>
              <p className="text-xs font-semibold tracking-widest uppercase text-teal-400 mb-2">
                Overview
              </p>
              <h2 className="text-xl font-bold text-slate-100">
                Role of the Clinician Evaluator
              </h2>
            </div>
            <p className="text-slate-300 leading-relaxed text-base lg:text-lg max-w-5xl">
              Thank you for participating in the validation of{" "}
              <span className="text-slate-100 font-semibold">Frac-MAS</span>. We
              are building a system designed not only to detect fractures but to
              explain them in language that patients can understand. As a
              clinical expert, your role is twofold:
            </p>
            <div className="grid sm:grid-cols-2 gap-4">
              <div className="flex gap-3 p-5 rounded-lg border border-teal-700/30 bg-teal-900/20">
                <div className="h-9 w-9 rounded bg-teal-600 flex items-center justify-center text-base font-bold flex-shrink-0 text-white">
                  1
                </div>
                <div>
                  <p className="font-bold text-slate-100 text-base">Verify</p>
                  <p className="text-slate-300 text-base">
                    Is the AI medically correct?
                  </p>
                </div>
              </div>
              <div className="flex gap-3 p-5 rounded-lg border border-slate-700 bg-slate-800/50">
                <div className="h-9 w-9 rounded bg-slate-600 flex items-center justify-center text-base font-bold flex-shrink-0 text-white">
                  2
                </div>
                <div>
                  <p className="font-bold text-slate-100 text-base">
                    Critique
                  </p>
                  <p className="text-slate-300 text-base">
                    Would this explanation make sense to a non-medical patient
                    without your intervention?
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Workflow */}
        <section className="py-12 px-6 lg:px-12 border-b border-slate-800">
          <div className="max-w-7xl mx-auto space-y-7">
            <div>
              <p className="text-xs font-semibold tracking-widest uppercase text-teal-400 mb-2">
                Protocol
              </p>
              <h2 className="text-xl font-bold text-slate-100">
                The 3-Step Evaluation Workflow
              </h2>
              <p className="text-slate-400 text-base mt-1">
                For each case in the form, you will follow this process:
              </p>
            </div>
            <div className="space-y-4">
              {workflowSteps.map((s) => (
                <div key={s.step} className="flex gap-4">
                  <div className="flex-shrink-0">
                    <div className="h-10 w-10 rounded bg-teal-600 flex items-center justify-center text-base font-bold text-white">
                      {s.step}
                    </div>
                  </div>
                  <div className="border border-slate-700 bg-slate-900/60 rounded-lg px-6 py-5 flex-1 space-y-3">
                    <h3 className="text-base lg:text-lg font-bold text-slate-100">
                      {s.title}
                    </h3>
                    <p className="text-slate-300 text-base">{s.subtitle}</p>
                    {s.bullets.length > 0 && (
                      <ul className="space-y-1.5">
                        {s.bullets.map((b, i) => (
                          <li
                            key={i}
                            className="flex gap-2 text-base text-slate-300"
                          >
                            <span className="text-teal-500 mt-0.5">·</span>
                            <span>{b}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Grading Rubrics */}
        <section className="py-14 px-6 lg:px-12 border-b border-slate-800 bg-slate-900/30">
          <div className="max-w-7xl mx-auto space-y-12">
            <div>
              <p className="text-xs font-semibold tracking-widest uppercase text-teal-400 mb-2">
                Grading Rubric
              </p>
              <h2 className="text-2xl font-bold text-slate-100">
                5-Star Scoring Criteria
              </h2>
              <p className="text-slate-400 text-sm mt-1">
                Two dimensions are rated on a 5-star scale for each case.
              </p>
            </div>

            {/* Q1 */}
            <div className="space-y-4">
              <div className="space-y-1 pb-2 border-b border-slate-800">
                <span className="text-xs font-bold uppercase tracking-wider text-teal-400 bg-teal-500/10 border border-teal-500/20 px-2 py-0.5 rounded">
                  Question 1
                </span>
                <h3 className="text-lg font-semibold text-slate-100 mt-2">
                  &ldquo;How technically accurate is the AI response?&rdquo;
                </h3>
                <p className="text-slate-500 italic text-sm">
                  Focus: Clinical Precision. Does the AI match your expert
                  diagnosis?
                </p>
              </div>
              <div className="space-y-2.5">
                {accuracyRubric.map((item) => (
                  <RubricCard key={item.stars} item={item} />
                ))}
              </div>
            </div>

            {/* Q2 */}
            <div className="space-y-4">
              <div className="space-y-1 pb-2 border-b border-slate-800">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400 bg-slate-700/50 border border-slate-600/30 px-2 py-0.5 rounded">
                  Question 2
                </span>
                <h3 className="text-lg font-semibold text-slate-100 mt-2">
                  &ldquo;How easy is it for a common person to
                  understand?&rdquo;
                </h3>
                <p className="text-slate-500 italic text-sm">
                  Focus: Patient Communication. Imagine the patient reads this
                  text on their phone before seeing you. Will they understand
                  it, or will they be confused/scared?
                </p>
              </div>
              <div className="space-y-2.5">
                {clarityRubric.map((item) => (
                  <RubricCard key={item.stars} item={item} />
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Download CTA */}
        <section className="py-12 px-6 lg:px-12">
          <div className="max-w-7xl mx-auto">
            <div className="border border-slate-700 bg-slate-900/60 rounded-lg p-8 text-center space-y-4">
              <h3 className="text-lg font-bold text-slate-100">
                Download the Original PDF
              </h3>
              <p className="text-slate-400 text-sm max-w-md mx-auto">
                The original document as distributed to clinician evaluators
                during the Frac-MAS validation study.
              </p>
              <a href="/Frac-MAS_Rubric.pdf" download="Frac-MAS_Rubric.pdf">
                <Button className="bg-teal-600 hover:bg-teal-700 text-white gap-2">
                  <Download className="h-4 w-4" />
                  Download Frac-MAS_Rubric.pdf
                </Button>
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="py-6 border-t border-slate-800 text-center text-slate-500 text-xs">
        <p>© 2026 Anonymous Authors · FRAC-MAS Project</p>
      </footer>
    </div>
  );
}
