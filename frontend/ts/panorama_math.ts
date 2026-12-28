// 360° 사진(equirectangular)과 실제 방 좌표를 잇는 계산.
// u는 사진 가로(0~1, 한 바퀴 360°), v는 세로(0 천장 ~ 1 바닥)다.

export interface SceneObject {
  id: string;
  type: string;
  label: string;
  cx: number;
  cy: number;
  w_m: number;
  d_m: number;
  height_m: number;
  base_m: number;
  rotation_deg: number;
  wall_mounted: boolean;
  art3d?: { svg: string; box: number[] } | null;
}

export interface SceneData {
  room: { width_m: number; depth_m: number };
  objects: SceneObject[];
}

/** 사진 위의 한 점 [u, v] */
export type PhotoPoint = [number, number];

/** 바닥 모서리는 창 쪽 벽의 왼쪽부터 오른쪽으로 돌면서 찍은 순서다 */
export interface PanoramaSpec {
  cameraHeight: number;
  corners: PhotoPoint[];
}

export interface Room {
  left: number;
  right: number;
  front: number;
  back: number;
  /** 사진 좌표에서 방이 돌아가 있는 각도(y축, 라디안) */
  yaw: number;
}

/** 바닥과 벽이 만나는 곳까지의 거리. 카메라 높이를 알면 내려다본 각도로 정해진다 */
export function floorEdgeDistance(cameraHeight: number, v: number): number {
  const down = (v - 0.5) * Math.PI;
  if (down <= 0) throw new Error("바닥 경계는 지평선보다 아래여야 합니다");
  return cameraHeight / Math.tan(down);
}

/** 사진 위의 점이 가리키는 바닥 위치 [x, z]. three.js는 u=0.5를 +x에 둔다 */
export function floorPoint([u, v]: PhotoPoint, cameraHeight: number): [number, number] {
  const far = floorEdgeDistance(cameraHeight, v);
  const theta = (u - 0.5) * 2 * Math.PI;
  return [Math.cos(theta) * far, Math.sin(theta) * far];
}

/** 카메라를 원점, 창 쪽 벽을 -z로 둔 직사각형 방. 찍은 점이 방을 이루지 못하면 null */
export function roomFromCorners({ cameraHeight, corners }: PanoramaSpec): Room | null {
  if (corners.length !== 4) return null;
  const [fl, fr, br, bl] = corners.map((c) => floorPoint(c, cameraHeight));
  // 네 변이 가리키는 방향을 길이만큼 믿고 평균 낸다. 한 점을 조금 잘못 찍어도 덜 흔들린다
  let cos = 0;
  let sin = 0;
  [[fl, fr], [bl, br]].forEach(([a, b]) => { cos += b[0] - a[0]; sin -= b[1] - a[1]; });
  [[fl, bl], [fr, br]].forEach(([a, b]) => { cos += b[1] - a[1]; sin += b[0] - a[0]; });
  const yaw = Math.atan2(sin, cos);
  const toRoom = ([x, z]: [number, number]) =>
    [x * Math.cos(yaw) - z * Math.sin(yaw), x * Math.sin(yaw) + z * Math.cos(yaw)];
  const [a, b, c, d] = [fl, fr, br, bl].map(toRoom);
  const room = {
    left: (a[0] + d[0]) / 2, right: (b[0] + c[0]) / 2,
    front: (a[1] + b[1]) / 2, back: (c[1] + d[1]) / 2, yaw,
  };
  // 사진은 방 안에서 찍었으므로 카메라(원점)가 네 벽 안에 있어야 한다
  return room.left < 0 && room.right > 0 && room.front < 0 && room.back > 0 ? room : null;
}

/** 위에서 본 가구의 가로·세로 절반. 돌린 가구는 가로와 세로가 섞인다 */
export function halfExtents(obj: Pick<SceneObject, "w_m" | "d_m" | "rotation_deg">): [number, number] {
  const a = (obj.rotation_deg * Math.PI) / 180;
  const c = Math.abs(Math.cos(a));
  const s = Math.abs(Math.sin(a));
  return [(obj.w_m * c + obj.d_m * s) / 2, (obj.w_m * s + obj.d_m * c) / 2];
}

/** 가구가 벽을 뚫지 않게 중심을 방 안으로 민다. 방보다 큰 가구는 가운데에 둔다 */
export function clampToRoom(x: number, z: number, half: [number, number], room: Room): [number, number] {
  const fit = (value: number, lo: number, hi: number) =>
    lo > hi ? (lo + hi) / 2 : Math.min(hi, Math.max(lo, value));
  return [
    fit(x, room.left + half[0], room.right - half[0]),
    fit(z, room.front + half[1], room.back - half[1]),
  ];
}

/** 평면도 좌표(왼쪽 위 원점, m)를 사진 속 방 좌표로 옮긴다. 방 크기가 다르면 비율로 맞춘다 */
export function placeInRoom(obj: SceneObject, from: SceneData["room"], room: Room): [number, number] {
  const x = room.left + (obj.cx / from.width_m) * (room.right - room.left);
  const z = room.front + (obj.cy / from.depth_m) * (room.back - room.front);
  return clampToRoom(x, z, halfExtents(obj), room);
}

/** 가구 윗면에 올려 둔 물건인지. x·z는 방 좌표의 중심이다 */
export function restsOn(
  item: { obj: SceneObject; x: number; z: number },
  support: { obj: SceneObject; x: number; z: number },
): boolean {
  if (item === support || item.obj.base_m < 0.05) return false;
  if (Math.abs(support.obj.base_m + support.obj.height_m - item.obj.base_m) > 0.15) return false;
  const [halfX, halfZ] = halfExtents(support.obj);
  return Math.abs(item.x - support.x) <= halfX && Math.abs(item.z - support.z) <= halfZ;
}
