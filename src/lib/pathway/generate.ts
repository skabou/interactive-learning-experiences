import { generateText, streamText, Output } from 'ai';
import type { FlexibleSchema } from 'ai';

import { pathwayModel } from '@/lib/model';
import {
  findLearningComponents,
  findProgression,
  findStandardStatement,
  type StandardStatement,
} from '@/lib/learning-commons/client';
import { layoutCrossword, sanitizeAnswer } from '@/lib/pathway/crossword';
import type { Anchor, DeepPartial, PathwayEvent } from '@/lib/pathway/events';
import {
  crosswordSpec,
  fractionAreaModelSpec,
  pathwayPlan,
  standardProposal,
  type CrosswordSpec,
  type FractionAreaModelSpec,
  type PathwayPlan,
} from '@/lib/pathway/schema';

export type { Anchor };

const MODEL = pathwayModel();

/**
 * Every stage here is the same shape: a schema, a system prompt, and a user
 * prompt, in and a validated object out. `generateObject` is deprecated in AI
 * SDK v7 in favour of `generateText` with an `output` spec, so that lives in
 * one place rather than being repeated at each call site.
 */
async function generateStructured<T>(options: {
  schema: FlexibleSchema<T>;
  system: string;
  prompt: string;
}): Promise<T> {
  const result = await generateText({
    model: MODEL,
    output: Output.object({ schema: options.schema }),
    system: options.system,
    prompt: options.prompt,
  });

  return result.output;
}

/**
 * The same call, surfaced incrementally. The plan is the slowest stage by far
 * and the only one whose intermediate state is worth showing, so it is the only
 * one that streams: each yielded object is a more complete version of the last.
 */
async function* streamStructured<T>(options: {
  schema: FlexibleSchema<T>;
  system: string;
  prompt: string;
}): AsyncGenerator<DeepPartial<T>, T> {
  const result = streamText({
    model: MODEL,
    output: Output.object({ schema: options.schema }),
    system: options.system,
    prompt: options.prompt,
  });

  for await (const partial of result.partialOutputStream) {
    yield partial as DeepPartial<T>;
  }

  return (await result.output) as T;
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max);

/**
 * Enforce the bounds the schema can't express (see the note in `schema.ts`).
 * The model is asked for these counts in prose and usually complies; this is
 * the backstop that keeps a chatty response from failing the whole request.
 */
function normalizePlan(plan: PathwayPlan): PathwayPlan {
  const outcomes = plan.outcomes.slice(0, 5);

  return {
    ...plan,
    outcomes,
    priorKnowledge: plan.priorKnowledge.slice(0, 4),
    misconceptions: plan.misconceptions.slice(0, 4),
    steps: plan.steps.slice(0, 6).map((step) => ({
      ...step,
      // A step pointing past the trimmed outcomes would break the UI's cross-reference.
      outcomeIndex: clamp(step.outcomeIndex, 0, Math.max(outcomes.length - 1, 0)),
    })),
  };
}

/**
 * Keep the widget solvable. The student picks a partition before selecting
 * parts, so the target denominator has to be among the offered choices —
 * otherwise the task the prompt states cannot be completed.
 */
function normalizeWidget(spec: FractionAreaModelSpec): FractionAreaModelSpec {
  const denominator = clamp(spec.denominator, 2, 12);
  const numerator = clamp(spec.numerator, 1, denominator);

  const choices = [...new Set([...spec.denominatorChoices, denominator])]
    .filter((value) => value >= 2 && value <= 12)
    .sort((a, b) => a - b)
    .slice(0, 6);

  return {
    ...spec,
    denominator,
    numerator,
    denominatorChoices: choices.includes(denominator) ? choices : [...choices, denominator].sort((a, b) => a - b),
  };
}

/**
 * A crossword is only a crossword if the words interlock. The model authors
 * terms, `layoutCrossword` decides which of them earn a square, and anything
 * that cannot cross what is already on the grid is dropped here rather than
 * shipped as a clue pointing at nothing.
 */
const MIN_CROSSWORD_ENTRIES = 5;
const MAX_CROSSWORD_ENTRIES = 18;

function normalizeCrossword(spec: CrosswordSpec): { widget: CrosswordSpec | null; note: string | null } {
  const requested = spec.entries.slice(0, MAX_CROSSWORD_ENTRIES);
  const layout = layoutCrossword(requested);

  if (layout.entries.length < MIN_CROSSWORD_ENTRIES) {
    return {
      widget: null,
      note: `Only ${layout.entries.length} of ${requested.length} generated terms interlocked into a grid — too few for a crossword, so none is shown.`,
    };
  }

  // Keep the survivors in their authored order, carrying the sanitized answer.
  // Layout is deterministic and greedy, so replaying it on this pruned list in
  // the browser reproduces exactly the grid measured here.
  const placed = new Set(layout.entries.map((entry) => entry.answer));
  const kept: CrosswordSpec['entries'] = [];
  const seen = new Set<string>();

  for (const entry of requested) {
    const answer = sanitizeAnswer(entry.answer);
    if (!placed.has(answer) || seen.has(answer)) continue;

    seen.add(answer);
    kept.push({ ...entry, answer });
  }

  return {
    widget: { ...spec, entries: kept },
    note: layout.unplaced.length
      ? `${layout.unplaced.length} generated term${layout.unplaced.length === 1 ? '' : 's'} could not interlock and was dropped from the crossword: ${layout.unplaced.join(', ')}.`
      : null,
  };
}

export type PathwayResult = {
  topic: string;
  anchor: Anchor;
  /** Codes the model proposed that the graph rejected — surfaced, not hidden. */
  rejectedCodes: string[];
  plan: PathwayPlan;
  widget: FractionAreaModelSpec | null;
  /** Why no widget, when widget is null. */
  widgetNote: string | null;
};

/**
 * Stage 1 — the model proposes standard codes for a free-text topic.
 * Nothing here is trusted; stage 2 checks every code against the graph.
 */
async function proposeStandardCodes(topic: string, gradeHint?: string) {
  return generateStructured({
    schema: standardProposal,
    system: [
      'You map a teaching topic to Common Core standard codes.',
      'Propose codes in official Common Core notation only: math like "3.NF.A.1", "5.NBT.A.2";',
      'ELA like "RI.5.2", "RL.4.3". Do not invent codes for frameworks like NGSS.',
      'Order candidates best-first. Prefer the single standard that most directly names the topic.',
      'A wrong guess is cheap — every code is verified against an authoritative graph before use.',
    ].join(' '),
    prompt: gradeHint
      ? `Topic: ${topic}\nGrade level: ${gradeHint}`
      : `Topic: ${topic}\nGrade level: infer the most typical one.`,
  });
}

/**
 * Stage 2 lives inline in `streamPathway`: resolving proposals in order against
 * the graph is the same loop as before, but each verdict is reported as it
 * lands instead of only the winner surviving. This is where the Learning
 * Commons stops being a lookup and starts being the source of truth — the
 * anchor standard's wording is the graph's, not the model's.
 */

/** Stage 3 — pull the pedagogical spine hanging off the anchor standard. */
async function loadGraphContext(standard: StandardStatement): Promise<Anchor> {
  const [learningComponents, prerequisites] = await Promise.all([
    findLearningComponents(standard.caseIdentifierUUID),
    findProgression(standard.caseIdentifierUUID, 'backward'),
  ]);

  return { standard, learningComponents, prerequisites };
}

/**
 * Stage 4 — author the pathway from verified facts.
 *
 * Yields partial plans as the model writes; returns the normalized final one.
 * `yield*` passes both through to the caller in one expression.
 */
async function* planPathway(
  topic: string,
  anchor: Anchor,
  gradeBand: string,
): AsyncGenerator<DeepPartial<PathwayPlan>, PathwayPlan> {
  const componentBlock = anchor.learningComponents.length
    ? anchor.learningComponents
        .map((c) => `- id: ${c.identifier}\n  skill: ${c.description}`)
        .join('\n')
    : '(none published for this standard — write outcomes yourself and set learningComponentId to null)';

  const prerequisiteBlock = anchor.prerequisites.length
    ? anchor.prerequisites
        .map((p) => `- ${p.statementCode} (grade ${p.gradeLevel}): ${p.description}`)
        .join('\n')
    : '(no prerequisite standards published)';

  const plan = yield* streamStructured({
    schema: pathwayPlan,
    system: [
      'You design a short student learning pathway from authoritative standards data.',
      'Ground every outcome in the supplied learning components: when a component fits, put its',
      'id in learningComponentId. Never invent component ids — use null instead.',
      'Outcomes are observable and student-facing. Steps run activate -> model -> practice -> check',
      'and each names the outcome it advances. Misconceptions are specific and diagnosable',
      '("thinks the parts need not be equal"), never generic ("finds fractions hard").',
    ].join(' '),
    prompt: [
      `Teacher's topic: ${topic}`,
      '',
      `Anchor standard ${anchor.standard.statementCode} (${anchor.standard.academicSubject}, grade ${anchor.standard.gradeLevels.join('/')}):`,
      anchor.standard.description,
      '',
      'Learning components (the authoritative skill decomposition):',
      componentBlock,
      '',
      'Prerequisite standards (unfinished learning to activate, not to reteach):',
      prerequisiteBlock,
      '',
      `Grade band: ${gradeBand}`,
    ].join('\n'),
  });

  return normalizePlan(plan);
}

/**
 * Stage 5a — the fraction area model.
 *
 * A manipulative only means something for the content it manipulates, so this
 * gates on the standard actually being about fractions and returns a note
 * otherwise rather than forcing every topic through a fraction model.
 */
const FRACTION_CODE = /^(3|4|5)\.NF\./;

async function generateFractionAreaModel(
  anchor: Anchor,
  plan: PathwayPlan,
): Promise<{ widget: FractionAreaModelSpec | null; note: string | null }> {
  if (!FRACTION_CODE.test(anchor.standard.statementCode)) {
    return {
      widget: null,
      note: `No widget generator is registered for ${anchor.standard.statementCode} yet. The only generator so far builds fraction area models (3–5.NF). The pathway above is still fully grounded in the graph.`,
    };
  }

  const componentBlock = anchor.learningComponents
    .map((c) => `- id: ${c.identifier}\n  skill: ${c.description}`)
    .join('\n');

  const spec = await generateStructured({
    schema: fractionAreaModelSpec,
    system: [
      'You configure an interactive fraction area model: the student picks how many equal parts',
      'to partition a whole into, then selects parts to build a target fraction.',
      'Choose a numerator and denominator that make the target learning component visible —',
      'a unit fraction (numerator 1) for partitioning skills, a non-unit fraction for composing.',
      'Keep the denominator inside the grade-level range the standard implies.',
      'The hint names the specific misconception a wrong answer reveals.',
    ].join(' '),
    prompt: [
      `Standard ${anchor.standard.statementCode}: ${anchor.standard.description}`,
      '',
      'Learning components:',
      componentBlock || '(none)',
      '',
      'Pathway outcomes:',
      plan.outcomes.map((o, i) => `${i + 1}. ${o.statement}`).join('\n'),
      '',
      'Known misconceptions:',
      plan.misconceptions.map((m) => `- ${m}`).join('\n'),
      '',
      'Configure the widget for the "model" step of this pathway.',
    ].join('\n'),
  });

  return { widget: normalizeWidget(spec), note: null };
}

/**
 * Stage 5b — the crossword.
 *
 * Every standard has vocabulary, so unlike the fraction model this runs for any
 * subject. The anchor standard and the pathway's outcomes supply the terms the
 * lesson is actually about; the prerequisite standards supply the shorter,
 * already-learned words that give the grid something to interlock with — recall
 * of prior knowledge doing double duty as puzzle scaffolding.
 */
async function generateCrossword(
  anchor: Anchor,
  plan: PathwayPlan,
): Promise<{ widget: CrosswordSpec | null; note: string | null }> {
  const componentBlock = anchor.learningComponents.length
    ? anchor.learningComponents.map((c) => `- id: ${c.identifier}\n  skill: ${c.description}`).join('\n')
    : '(none published for this standard — set learningComponentId to null)';

  const prerequisiteBlock = anchor.prerequisites.length
    ? anchor.prerequisites
        .map((p) => `- ${p.statementCode} (grade ${p.gradeLevel}): ${p.description}`)
        .join('\n')
    : '(no prerequisite standards published — draw the supporting terms from the anchor standard instead)';

  const spec = await generateStructured({
    schema: crosswordSpec,
    system: [
      'You write the terms and clues for a vocabulary crossword. You do not lay out a grid:',
      'the words are interlocked by an algorithm afterwards, and any word that cannot cross',
      'another is thrown away — so supply words that share letters, and plenty of short ones.',
      'Terms are the vocabulary this standard makes students read, say and write — words that',
      'would earn a place on the classroom word wall. Never lift incidental words out of the',
      'phrasing of a standard: in "the quantity formed by 1 part", the term being taught is',
      '"unit fraction", not "quantity" or "formed". Draw the central terms from the anchor',
      'standard, its learning components and the learning outcomes; mark those source',
      '"anchor". Fill the rest from the prerequisite standards, marked source "prerequisite",',
      'so solving the puzzle rehearses the prior knowledge the lesson depends on.',
      'Set sourceCode to the statement code the term came from.',
      'A clue defines or exemplifies the term in the plainest language the grade band allows.',
      'Never put the answer, its plural, or a word sharing its root inside its own clue.',
      'Write clues in words, never in LaTeX or symbols. Where a known misconception has a',
      'name, clue the correct term precisely enough to rule the misconception out.',
      'No proper nouns, no abbreviations, no two entries meaning the same thing.',
    ].join(' '),
    prompt: [
      `Big idea of the lesson: ${plan.bigIdea}`,
      '',
      `Anchor standard ${anchor.standard.statementCode} (${anchor.standard.academicSubject}, grade ${anchor.standard.gradeLevels.join('/')}):`,
      anchor.standard.description,
      '',
      'Learning components:',
      componentBlock,
      '',
      'Learning outcomes this puzzle consolidates:',
      plan.outcomes.map((o, i) => `${i + 1}. ${o.statement}`).join('\n'),
      '',
      'Prerequisite standards (source of the supporting terms):',
      prerequisiteBlock,
      '',
      'Misconceptions the clues should not reinforce:',
      plan.misconceptions.map((m) => `- ${m}`).join('\n'),
      '',
      `Grade band: ${plan.gradeBand}. Write the puzzle for the "practice" step of this pathway.`,
    ].join('\n'),
  });

  return normalizeCrossword(spec);
}

/**
 * The whole pipeline, as a stream of events.
 *
 * The stages were already sequential and independently meaningful, so this adds
 * no orchestration — it just stops discarding the intermediate results. The
 * verdict events matter most: watching the graph reject a model-proposed code
 * is the clearest statement of what this product does.
 */
export async function* streamPathway(
  topic: string,
  gradeHint?: string,
): AsyncGenerator<PathwayEvent> {
  yield { type: 'stage', stage: 'propose', status: 'active' };
  const proposal = await proposeStandardCodes(topic, gradeHint);
  yield { type: 'candidates', candidates: proposal.candidates };
  yield {
    type: 'stage',
    stage: 'propose',
    status: 'done',
    detail: `${proposal.candidates.length} candidate${proposal.candidates.length === 1 ? '' : 's'}`,
  };

  // Resolve in order and report each verdict, rather than only the winner.
  yield { type: 'stage', stage: 'verify', status: 'active' };
  const rejected: string[] = [];
  let standard: StandardStatement | null = null;

  for (const candidate of proposal.candidates) {
    const match = await findStandardStatement(candidate.statementCode);
    yield { type: 'verdict', code: candidate.statementCode, resolved: Boolean(match) };

    if (match) {
      standard = match;
      break;
    }
    rejected.push(candidate.statementCode);
  }

  if (!standard) {
    yield {
      type: 'error',
      message: `No proposed standard resolved in the Learning Commons graph. Tried: ${proposal.candidates
        .map((c) => c.statementCode)
        .join(', ')}. Try naming the topic more concretely, or include a grade level.`,
    };
    return;
  }

  yield { type: 'stage', stage: 'verify', status: 'done', detail: standard.statementCode };

  yield { type: 'stage', stage: 'graph', status: 'active' };
  const anchor = await loadGraphContext(standard);
  yield { type: 'anchor', anchor };
  yield {
    type: 'stage',
    stage: 'graph',
    status: 'done',
    detail: `${anchor.learningComponents.length} components · ${anchor.prerequisites.length} prerequisites`,
  };

  yield { type: 'stage', stage: 'plan', status: 'active' };
  const planStream = planPathway(topic, anchor, proposal.gradeBand);
  let planResult = await planStream.next();

  while (!planResult.done) {
    yield { type: 'plan-partial', plan: planResult.value };
    planResult = await planStream.next();
  }

  const plan = planResult.value;
  yield { type: 'plan', plan };
  yield { type: 'stage', stage: 'plan', status: 'done', detail: `${plan.steps.length} steps` };

  yield { type: 'stage', stage: 'widget', status: 'active' };

  // Both generators start now and are awaited in a fixed order: the run takes
  // as long as the slower one rather than their sum, and the widgets still
  // arrive in the order the pathway uses them — model first, then practice.
  const pending = [
    generateFractionAreaModel(anchor, plan),
    generateCrossword(anchor, plan),
  ];

  let built = 0;
  for (const generator of pending) {
    const { widget, note } = await generator;
    if (widget) built += 1;
    yield { type: 'widget', widget, note };
  }

  yield {
    type: 'stage',
    stage: 'widget',
    status: built > 0 ? 'done' : 'skipped',
    detail: built > 0 ? `${built} widget${built === 1 ? '' : 's'}` : 'No generator produced one',
  };
  yield { type: 'done' };
}
