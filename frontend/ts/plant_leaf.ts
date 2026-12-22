// 위에서 본 잎 윤곽을 휘어진 얇은 면으로 바꾼다.
// 윤곽을 그대로 세우면 잎이 높이만큼 두꺼운 판이 되어 커튼처럼 보인다.

export interface Point {
  x: number;
  y: number;
}

export interface LeafSurface {
  positions: number[];
  uvs: number[];
  indices: number[];
}

const STEPS = 10;
const MIN_WIDTH = 0.42; // 길이 대비 최소 폭. AI가 잎을 선처럼 가늘게 그리면 멀리서 안 보인다
const MAX_DROP = 0.55; // 길이 대비 최대 처짐. 짧은 잎이 수직으로 꺾이지 않게 한다
const FOLD = 0.22; // 폭 대비 가장자리가 들리는 정도. 평평하면 옆에서 볼 때 사라진다

const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

/** 잎이 붙은 줄기 끝. 윤곽에서 가장 가까운 것을 고른다 */
export function nearestStem<T extends Point>(outline: Point[], tips: T[]): T {
  const gap = (tip: T) => Math.min(...outline.map((p) => distance(p, tip)));
  return tips.reduce((best, tip) => (gap(tip) < gap(best) ? tip : best));
}

/** 점이 윤곽 안에 있는지. 줄기 밑동을 덮는 도형은 잎이 아니라 화분이나 흙이다 */
export function covers(outline: Point[], p: Point): boolean {
  return outline.reduce((inside, a, i) => {
    const b = outline[(i + 1) % outline.length];
    const crosses = a.y > p.y !== b.y > p.y && p.x < a.x + ((p.y - a.y) / (b.y - a.y)) * (b.x - a.x);
    return crosses ? !inside : inside;
  }, false);
}

/** 잎맥 높이. 줄기에서 살짝 솟았다가 끝으로 갈수록 처진다. drop은 끝이 내려가는 길이(m) */
export function leafHeight(t: number, rootHeight: number, drop: number): number {
  return rootHeight + drop * (0.9 * t - 1.9 * t * t);
}

/** outline은 바닥 좌표(m), 결과는 y가 위인 three.js 좌표다 */
export function leafSurface(outline: Point[], stem: Point, rootHeight: number, drop: number): LeafSurface | null {
  if (outline.length < 3) return null;
  const root = outline.reduce((a, b) => (distance(b, stem) < distance(a, stem) ? b : a));
  const tip = outline.reduce((a, b) => (distance(b, root) > distance(a, root) ? b : a));
  const length = distance(root, tip);
  if (length < 1e-4) return null;
  const ux = (tip.x - root.x) / length;
  const uy = (tip.y - root.y) / length;
  // 잎 방향(along)과 폭 방향(across)으로 바꾼 윤곽
  const local = outline.map((p) => {
    const dx = p.x - root.x;
    const dy = p.y - root.y;
    return { along: dx * ux + dy * uy, across: dy * ux - dx * uy };
  });

  const sag = Math.min(drop, length * MAX_DROP);

  const surface: LeafSurface = { positions: [], uvs: [], indices: [] };
  const rows = Array.from({ length: STEPS + 1 }, (_, i) => {
    const at = (i / STEPS) * length;
    const cuts: number[] = [];
    if (i > 0 && i < STEPS) {
      local.forEach((a, k) => {
        const b = local[(k + 1) % local.length];
        if (a.along <= at === b.along <= at) return;
        cuts.push(a.across + ((at - a.along) / (b.along - a.along)) * (b.across - a.across));
      });
    }
    return cuts.length ? [Math.min(...cuts), Math.max(...cuts)] : [0, 0];
  });
  const widest = Math.max(...rows.map(([lo, hi]) => hi - lo));
  if (widest < 1e-5) return null;
  const widen = Math.max(1, (length * MIN_WIDTH) / widest);

  rows.forEach(([lo, hi], i) => {
    const t = i / STEPS;
    const at = t * length;
    const middle = (lo + hi) / 2;
    const half = ((hi - lo) / 2) * widen;
    const height = leafHeight(t, rootHeight, sag);
    [middle - half, middle, middle + half].forEach((across, side) => {
      surface.positions.push(
        root.x + ux * at - uy * across,
        height + (side === 1 ? 0 : half * 2 * FOLD),
        root.y + uy * at + ux * across,
      );
      surface.uvs.push(side / 2, t);
    });
    if (i === STEPS) return;
    const v = i * 3;
    [v, v + 1].forEach((n) => surface.indices.push(n, n + 1, n + 3, n + 1, n + 4, n + 3));
  });
  return surface;
}
