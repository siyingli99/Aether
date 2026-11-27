export type XY = [number, number]

export interface SceneSummary {
  id: string; name?: string; dataset?: string; frame_dt?: number; frames?: number
  vehicle?: string; has_map?: boolean; has_network?: boolean; error?: string
}

export interface AgentInfo {
  id: string; title: string; kind: 'builtin' | 'adapter'; description: string
  cameras: string[]; lidar: boolean; plan?: { frame: string; axes: string; dt: number }
}

export interface VehicleProfile { name: string; length: number; width: number; height: number; wheelbase: number }

export interface PedestrianAsset { name: string; path: string; scene?: string | null; size?: number[] | null; preview: boolean }
export interface MotionLibrary { id: string; label: string; clips: number }
export interface RefinerChoice { id: string; label: string }

export interface Catalog {
  scenes: SceneSummary[]; agents: AgentInfo[]; assets: string[]; vehicles: VehicleProfile[]
  pedestrian_assets: PedestrianAsset[]; motions: MotionLibrary[]
  bikes?: { name: string; kind: string; size_lwh_m?: number[] }[]
  refiners: { camera: RefinerChoice[]; lidar: boolean }
  defaults: Scenario
}

export interface Lane { id: string; kind: string; centerline: XY[]; polygon: XY[]; width: number }

export interface RecordedActor {
  ref: string; kind: 'vehicle' | 'pedestrian'; x: number; y: number; yaw: number
  length: number; width: number; height: number; first_frame: number; last_frame: number; path: XY[]
}

export interface SceneDetail {
  id: string; name: string; dataset: string; frame_dt: number; duration_s: number
  vehicle: { name: string; length: number; width: number; height: number; wheelbase: number }
  route: XY[]; ego_start: { x: number; y: number; yaw: number }
  lanes: Lane[]; drivable: XY[][]; recorded: RecordedActor[]
}

/** A vehicle placed in the editor (becomes traffic.vehicles[] in the scenario). */
export interface PlacedVehicle {
  id: string; x: number; y: number; yaw: number
  length: number; width: number; height: number
  controller: 'static' | 'constant' | 'plugin'
  speed: number; pluginClass: string
  replaces?: string            // "RigidNodes/3": move a reconstructed car instead of an asset
}

export type TriggerKind = 'arrival_ttc' | 'ttc' | 'distance' | 'start'

/** A crossing pedestrian placed in the editor (becomes pedestrians.walkers[]). */
export interface PlacedWalker {
  id: string; asset: string          // asset name in data/assets/pedestrians
  at: number                         // metres along the logged route where it crosses
  side: 'right' | 'left'; halfWidth: number; speed: number
  trigger: TriggerKind; value: number
  bike?: string | null               // rides data/assets/bikes/<bike> (cyclist)
}

export interface Scenario {
  scene: string; name?: string | null
  sim: { dt: number; max_steps: number; seed: number; tracker?: 'pure_pursuit' | 'ilqr' }
  ego: { vehicle: string; start: 'logged' | { x: number; y: number; yaw: number }; speed: 'logged' | number; allow_reverse: boolean }
  traffic: { hide_originals: boolean; keep: string[]; assets: string[]; max_vehicles: number; model: Record<string, unknown> | null; vehicles: Record<string, unknown>[] }
  refine: { enabled: boolean; required: boolean; model: string; max_side: number; timestep: number; dtype: string; cuda: string | null }
  termination: { stop_on: string[]; at_fault_only: boolean; off_road_tolerance: number; [k: string]: unknown }
  output: { videos: boolean; bev_fps: number; trajectory_hz: number; [k: string]: unknown }
  agent: { name: string | null; cuda: string; options: Record<string, unknown> }
  [k: string]: unknown
}

export interface Job {
  id: string; status: 'running' | 'succeeded' | 'failed' | 'cancelled'
  scene: string; agent: string; created: string; dir: string; run?: string | null; returncode?: number | null
  kind?: 'run' | 'family'
}

export interface FamilyRun { value: number; run: string; safe: boolean; metrics: Metrics }
export interface FamilySummary { values: number[]; safe: boolean[]; boundary: number | null; safe_auc: number; mean_ds: number | null; min_gap: number | null; runs: number }
export interface Family {
  name: string; scene: string; agent: string; walker: string; parameter: string; values: number[]
  status: 'running' | 'done'; current: number | null; runs: FamilyRun[]; summary: FamilySummary | null; job: Job
}

export interface Metrics {
  nc: number; dac: number; ttc: number; comfort: number; ep: number; rc: number; score: number
  duration_s: number; distance_m: number; mean_speed: number; collisions: number
  at_fault_collisions: number; static_collisions: number; off_road_steps: number
  min_ttc_s: number | null; terminated_by: string | null; comfort_detail: Record<string, number>
  driving_score?: number; pedestrian_collisions?: number; min_pedestrian_distance_m?: number | null
  off_road_incidents?: number; penalties?: Record<string, number> | { type: string; factor: number }[]
}

export interface RunSummary {
  id: string; scene: string; agent: string; started: string; steps: number
  terminated_by: string | null; wall_s: number; metrics: Metrics | null; complete: boolean
}

export interface RunDetail extends RunSummary {
  events: Record<string, string>[]; files: string[]; base_url: string; run: Record<string, unknown>
}
