"use client";
import { useState } from "react";
import { Search, ArrowUpRight, RotateCcw, Columns2 } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  ResponsiveContainer,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { Head, Button, Wait, post } from "./ui";
import full from "./full.json";
import sample from "./sample.json";
import live from "./serving.json";
const prompts = [
  "What is an emergency fund?",
  "What is a credit score?",
  "How do interest rates affect bond prices?",
  "What is the difference between an ETF and a mutual fund?",
  "How does compound interest work?",
];
const methods: Record<string, string> = {
  bm25: "BM25",
  dense: "Dense",
  hybrid: "Hybrid",
  rerank: "Hybrid + MiniLM",
};
type Doc = { id: string; text: string; score: number };
type Result = {
  method: string;
  latency_ms: number;
  count: number;
  mode: string;
  summary?: string;
  fallback?: string;
  evidence: { id: string; quote: string }[];
  documents: Doc[];
  comparison: Record<string, Doc[]>;
};
function Sources({ docs, prefix }: { docs: Doc[]; prefix: string }) {
  return (
    <>
      {docs.map((d, i) => (
        <details className="doc" key={d.id} id={prefix + d.id}>
          <summary>
            <span className="kicker">
              {i + 1}　FiQA {d.id}
            </span>
            <span className="float-right mini">{d.score.toFixed(4)}</span>
            <span className="excerpt">{d.text}</span>
          </summary>
          <p>
            {d.text}
            {d.text.length === 3500 ? "…" : ""}
          </p>
        </details>
      ))}
    </>
  );
}
function Bench() {
  const [set, change] = useState(0),
    [metric, select] = useState("ndcg10");
  const data = [live, full, sample][set];
  const rows = Object.entries(data.scores).map(([name, v]) => ({
    name: methods[name] || name,
    ...v,
  }));
  return (
    <>
      <h1>Retrieval benchmarks</h1>
      <p>FiQA test judgments · {data.n} queries · scores multiplied by 100</p>
      <div className="flex gap-2 flex-wrap my-6">
        {["Serving CPU", "Research · full", "Research · sample"].map((s, i) => (
          <Button
            variant="outline"
            key={i}
            onClick={() => change(i)}
            aria-pressed={set === i}
          >
            {s}
          </Button>
        ))}
      </div>
      {set === 2 && (
        <p className="mini my-4">
          Replaying the original depth-100 BGE reranker on this same sample
          scored 40.57 NDCG@10 and took 28.11 seconds per query on average. The
          selected BGE run below uses depth 20.
        </p>
      )}
      <div className="panel">
        <select
          aria-label="Metric"
          value={metric}
          onChange={(e) => select(e.target.value)}
        >
          {["ndcg10", "mrr10", "r10"].map((s) => (
            <option key={s} value={s}>
              {s.toUpperCase()}
            </option>
          ))}
        </select>
        <ResponsiveContainer width="100%" height={245}>
          <BarChart data={rows} layout="vertical">
            <CartesianGrid horizontal={false} />
            <YAxis
              width={105}
              tick={{ fontSize: 11 }}
              dataKey="name"
              type="category"
            />
            <XAxis type="number" />
            <Tooltip />
            <Bar
              dataKey={metric}
              fill="#3057a1"
              barSize={20}
              radius={[0, 3, 3, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Method",
                  "NDCG@10",
                  "MRR@10",
                  "Recall@10",
                  ...(set
                    ? ["R@50", "R@100", "R@200", "Mean ms", "P95 ms"]
                    : []),
                ].map((s) => (
                  <th key={s}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name}>
                  <td>{r.name}</td>
                  {Object.values(r)
                    .slice(1)
                    .map((v, i) => (
                      <td key={i}>{Number(v).toFixed(2)}</td>
                    ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p>
        {set === 0
          ? "Same ONNX code as the service, measured locally on Apple silicon. All four rankings together averaged 328.57 ms, p95 373.68 ms. Network time excluded."
          : set === 1
            ? "Development-selected fusion improves full-test NDCG but gives up recall at 200. Its two lists contain at most 150 unique candidates."
            : "Seed 42. The selected hybrid loses ground on this subset. Research reranking rescores its first 20 hits with BGE v2-m3."}
      </p>
      <p>
        NDCG rewards relevant hits near the top. MRR considers the first
        relevant hit. Recall measures the fraction of known relevant documents
        found. None measures answer quality.
      </p>
    </>
  );
}
export default function Page() {
  const [page, change] = useState(0),
    [query, type] = useState(prompts[0]),
    [method, pick] = useState("hybrid"),
    [res, set] = useState<Result>(),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  function clear() {
    set(undefined);
    warn("");
  }
  async function ask(compare = false, q = query) {
    clear();
    wait(true);
    try {
      set(
        await post(compare ? "/compare" : "/ask", {
          question: q,
          method,
          limit: 5,
        }),
      );
    } catch (e) {
      warn((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <Head
        labels={["Research", "Benchmarks", "Methodology"]}
        page={page}
        change={change}
      />
      <main>
        <div hidden={page !== 0}>
          <div className="kicker mb-3">FiQA 2018　/　57,638 passages</div>
          <div className="flex items-center justify-between gap-3">
            <h1>Search financial discussions</h1>
            <Button
              variant="ghost"
              disabled={busy}
              onClick={() => {
                type(prompts[0]);
                pick("hybrid");
                clear();
              }}
            >
              <RotateCcw size={15} />
              Reset
            </Button>
          </div>
          <p>
            Find historical explanations, inspect sources and compare rankings.
          </p>
          <form
            className="panel my-6"
            onSubmit={(e) => {
              e.preventDefault();
              ask();
            }}
          >
            <fieldset disabled={busy}>
              <div className="flex flex-wrap gap-3">
                <input
                  className="flex-1 min-w-52 h-12"
                  aria-label="Question"
                  placeholder="Ask a financial question"
                  required
                  minLength={3}
                  maxLength={300}
                  value={query}
                  onChange={(e) => {
                    type(e.target.value);
                    clear();
                  }}
                />
                <Button className="h-12" type="submit">
                  <Search size={17} />
                  Search
                </Button>
              </div>
              <div className="flex gap-2 mt-4 flex-wrap">
                {Object.entries(methods).map(([k, v]) => (
                  <Button
                    size="sm"
                    type="button"
                    variant="outline"
                    key={k}
                    aria-pressed={method === k}
                    onClick={() => {
                      pick(k);
                      clear();
                    }}
                  >
                    {v}
                  </Button>
                ))}
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="ml-auto"
                  disabled={query.trim().length < 3}
                  onClick={() => ask(true)}
                >
                  <Columns2 size={16} />
                  Compare methods
                </Button>
              </div>
              <p className="mini mt-3">
                Search may send your question and shortlisted quotes to Gemini.
                Leave out personal information. Compare methods uses retrieval
                only.
              </p>
            </fieldset>
          </form>
          {busy ? (
            <Wait />
          ) : error ? (
            <div role="alert">{error}</div>
          ) : !res ? (
            <div className="panel">
              <h2>Try a question</h2>
              {prompts.map((q) => (
                <button
                  key={q}
                  className="prompt"
                  onClick={() => {
                    type(q);
                    ask(false, q);
                  }}
                >
                  {q}
                  <ArrowUpRight size={16} />
                </button>
              ))}
            </div>
          ) : (
            <>
              <div className="mini mb-4">
                {res.latency_ms.toFixed(0)} ms retrieval · {res.count} passages
                per method ·{" "}
                {res.evidence ? methods[res.method] : "Shared candidate search"}
              </div>
              {res.evidence ? (
                <div className="grid md:grid-cols-[1fr_1.25fr] gap-5 items-start">
                  <section className="panel answer">
                    <div className="kicker">{res.mode}</div>
                    {res.summary && <p className="my-3">{res.summary}</p>}
                    {res.fallback && <p className="mini">{res.fallback}</p>}
                    {res.evidence.length ? (
                      res.evidence.map((e) => (
                        <blockquote key={e.id + e.quote}>
                          {e.quote}{" "}
                          <a
                            href={"#ref" + e.id}
                            onClick={() =>
                              document
                                .getElementById("ref" + e.id)
                                ?.setAttribute("open", "")
                            }
                          >
                            [{e.id}]
                          </a>
                        </blockquote>
                      ))
                    ) : (
                      <p>
                        These sources do not provide enough evidence. Try a
                        general finance concept.
                      </p>
                    )}
                    <p className="mini">
                      Quoted discussion excerpts may be incomplete or outdated.
                      Check each passage in context.
                    </p>
                  </section>
                  <section className="panel">
                    <h2>Ranked sources</h2>
                    <p className="mini">
                      Expand any result to read its passage.
                    </p>
                    <Sources docs={res.documents} prefix="ref" />
                  </section>
                </div>
              ) : (
                <>
                  <p>
                    Scores have different units. Compare ranks and overlap
                    across methods.
                  </p>
                  <div className="grid md:grid-cols-2 gap-4 mt-4">
                    {Object.entries(res.comparison).map(([k, v]) => (
                      <section className="panel" key={k}>
                        <h2>{methods[k]}</h2>
                        <Sources prefix={k} docs={v} />
                      </section>
                    ))}
                  </div>
                </>
              )}
            </>
          )}
        </div>
        {page === 1 ? (
          <Bench />
        ) : page === 2 ? (
          <article className="panel article">
            <h1>How retrieval works</h1>
            <h2>Two independent rankings</h2>
            <p>
              BM25 rewards exact words, adjusted for rarity and passage length.
              Dense search compares normalized BGE vectors by cosine similarity.
              Both use all 57,638 documents.
            </p>
            <h2>Fusion and reranking</h2>
            <p>
              We sum weight divided by (5 + rank), giving 15% to the first 50
              keyword hits and 85% to the first 100 semantic hits. Optional
              MiniLM scores the top ten question–passage pairs. Its logits,
              cosine similarity, BM25 and fusion scores have different scales.
            </p>
            <h2>Grounding</h2>
            <p>
              Answers show source quotations. Citation IDs come directly from
              the retrieved records. Gemini can summarize up to two quotations.
              Checks on wording and numbers cannot guarantee factual accuracy.
              The service falls back to term overlap, or withholds the answer
              when support is weak.
            </p>
            <h2>Evidence limits</h2>
            <p>
              Historical forum comments may disagree. The search index uses
              quantized BGE and MiniLM. The research benchmark uses
              floating-point BGE vectors and a larger BGE reranker.
            </p>
          </article>
        ) : null}
        <footer>
          <a href="https://huggingface.co/datasets/BeIR/fiqa">
            BEIR / FiQA-2018
          </a>{" "}
          ·{" "}
          <a href="https://creativecommons.org/licenses/by-sa/4.0/">
            CC BY-SA 4.0
          </a>{" "}
          · Historical excerpts for research only. No personalised financial
          advice.
        </footer>
      </main>
    </>
  );
}
