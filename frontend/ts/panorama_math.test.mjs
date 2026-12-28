import assert from "node:assert/strict";
import test from "node:test";
import { clampToRoom, floorEdgeDistance, halfExtents, placeInRoom, restsOn, roomFromCorners } from "../static/js/panorama_math.js";

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);
const room = { left: -1.5, right: 1.5, front: -2, back: 2 };

test("45도로 내려다본 바닥 경계는 카메라 높이만큼 떨어져 있다", () => {
  near(floorEdgeDistance(1.5, 0.75), 1.5);
  assert.throws(() => floorEdgeDistance(1.5, 0.4));
});

// 방 좌표의 모서리를 yaw만큼 돌려 사진 위의 점으로 바꾼다(찍는 과정의 반대)
const photograph = ({ left, right, front, back }, yaw, h) =>
  [[left, front], [right, front], [right, back], [left, back]].map(([lx, lz]) => {
    const x = lx * Math.cos(yaw) + lz * Math.sin(yaw);
    const z = -lx * Math.sin(yaw) + lz * Math.cos(yaw);
    return [0.5 + Math.atan2(z, x) / (2 * Math.PI), 0.5 + Math.atan2(h, Math.hypot(x, z)) / Math.PI];
  });

test("바닥 모서리 네 점에서 방 크기와 돌아간 각도를 되찾는다", () => {
  const truth = { left: -1, right: 2, front: -2.5, back: 1.5 };
  for (const yaw of [-3, -0.4, 0, 1.2, 2.9]) {
    const found = roomFromCorners({ cameraHeight: 1.6, corners: photograph(truth, yaw, 1.6) });
    Object.entries(truth).forEach(([side, value]) => near(found[side], value));
    near(found.yaw, yaw);
  }
});

test("반대로 돌며 찍거나 점이 모자라면 방으로 보지 않는다", () => {
  const corners = photograph(room, 0.3, 1.5);
  assert.equal(roomFromCorners({ cameraHeight: 1.5, corners: [...corners].reverse() }), null);
  assert.equal(roomFromCorners({ cameraHeight: 1.5, corners: corners.slice(0, 3) }), null);
});

test("90도 돌린 가구는 가로와 세로가 바뀐다", () => {
  const [x, z] = halfExtents({ w_m: 2, d_m: 1, rotation_deg: 90 });
  near(x, 0.5);
  near(z, 1);
});

test("가구는 벽을 넘지 않고, 방보다 크면 가운데에 놓인다", () => {
  assert.deepEqual(clampToRoom(5, -5, [0.5, 0.5], room), [1, -1.5]);
  assert.deepEqual(clampToRoom(5, 0, [4, 0.5], room), [0, 0]);
});

test("크기가 다른 방의 가운데는 가운데로 옮겨진다", () => {
  const obj = { cx: 2, cy: 3, w_m: 1, d_m: 1, rotation_deg: 0 };
  const [x, z] = placeInRoom(obj, { width_m: 4, depth_m: 6 }, room);
  near(x, 0);
  near(z, 0);
});

test("높이가 맞고 윗면 안에 있는 물건만 올려 둔 것으로 본다", () => {
  const stand = { obj: { base_m: 0, height_m: 0.5, w_m: 0.4, d_m: 0.6, rotation_deg: 0 }, x: 1, z: 1 };
  const lamp = (base_m, x) => ({ obj: { base_m, height_m: 0.4, w_m: 0.3, d_m: 0.3, rotation_deg: 0 }, x, z: 1 });
  assert.ok(restsOn(lamp(0.52, 1.1), stand));
  assert.ok(!restsOn(lamp(0, 1), stand)); // 바닥에 선 스탠드
  assert.ok(!restsOn(lamp(0.52, 1.5), stand)); // 옆에 떨어진 조명
  assert.ok(!restsOn(lamp(1.4, 1), stand)); // 천장 조명
});
