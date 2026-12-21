import type { components } from './generated/api';
type Schemas = components['schemas'];
export type Mode = Schemas['RunSummary']['mode'];
export type RunAction = Schemas['RunView']['available_actions'][number];
export type ResumeBody = Schemas['ResumeBody'];
export type UserDecision = Schemas['UserDecision'];
export type ReviewSelection = Schemas['ReviewSelection'];
export type InteractionMode = NonNullable<Schemas['RunRequest']['interaction_mode']>;
export type TaskPage = Schemas['TaskPage'];
export type APIErrorBody = Schemas['APIError'];
export interface Session {
  authenticated: boolean;
  localDevelopment?: boolean;
  localTesting?: boolean;
  history?: 'server';
  scope: string;
  user: { id: string; isAdmin: boolean };
}
export type Capabilities = Schemas['CapabilitiesResponse'];
export type MemoryRunReceipt = Schemas['MemoryRunReceipt'];
export type MemoryFact = Schemas['MemoryFactResponse'];
export type MemoryEpisode = Schemas['MemoryEpisodeResponse'];
export type MemoryFactPage = Schemas['MemoryFactPage'];
export type MemoryEpisodePage = Schemas['MemoryEpisodePage'];
export type MemoryForgetResponse = Schemas['MemoryForgetResponse'];
export type MemoryAuditPage = Schemas['MemoryAuditPage'];
export interface FileRef { filename: string; size_bytes: number; key?: string }
export interface Resource {
  id: string; owner_id: string; revision: number; enabled: boolean; created_at: string; updated_at: string;
  definition: {
    name: string; description: string; kind: string; version: string; source: string;
    format?: string; purpose?: 'analysis' | 'knowledge' | 'both'; artifact?: FileRef;
    [key: string]: unknown;
  };
}
export type PlanStep = Schemas['PlanStep'];
export type PlanDraft = Schemas['PlanDraft'];
export type TaskPlan = Schemas['TaskPlan'];
export type PendingDecision = Schemas['PendingDecisionResponse'];
export type Artifact = Schemas['ArtifactResponse'];
export type ArtifactContent = Schemas['ArtifactContentResponse'];
export type RunResult = Schemas['RunResultResponse'];
export type RunView = Schemas['RunView'];
export type DependencyPreparation = Schemas['DependencyPreparation'];
export type KnowledgeDocument = Schemas['KnowledgeDocument'];
export type KnowledgePacket = Schemas['KnowledgePacket'];
export interface RagReviewDraft {
  decisionId: string; excluded: string[];
}
export type RunEvent = Schemas['HTTPRunEvent'];
// The browser assigns identifiers before submission so an uncertain response
// can be checked without accidentally creating a second run.
export type RunRequest = Schemas['RunRequest'] & Required<Pick<Schemas['RunRequest'], 'run_id' | 'session_id' | 'mode'>>;
export type LocalSubmissionStatus = 'submitting' | 'submission_unknown' | 'rejected';
export type RunIndex = Omit<Schemas['RunSummary'], 'status' | 'terminal'> & {
  status: Schemas['RunSummary']['status'] | LocalSubmissionStatus; terminal?: boolean;
};
export type TaskIndex = Omit<Schemas['TaskSummary'], 'runs'> & { runs: RunIndex[] };
export interface Selection {
  resources: Resource[]; binding_revision: number | null;
  conflicts: { key: string; candidates: Resource[]; differences: Record<string, unknown[]> }[];
}
export interface Draft {
  query: string; mode: Mode; interactionMode: InteractionMode; comparePlans: boolean;
  useMemory: boolean; persistMemory: boolean; focus: Resource[];
}
export interface PlanReviewDraft {
  decisionId: string; candidateId: string; mode: NonNullable<ReviewSelection['mode']>; stepIds: string[];
}
