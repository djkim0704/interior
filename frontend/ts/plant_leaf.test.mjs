import assert from "node:assert/strict";
import test from "node:test";
import { covers, leafSurface, nearestStem } from "../static/js/plant_leaf.js";

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);
const outline = [{ x: 0, y: 0 }, { x: 0.1, y: -0.02 }, { x: 0.2, y: 0 }, { x: 0.1, y: 0.02 }];

test("잎은 줄기 쪽에서 시작해 끝이 더 낮다", () => {
  const { positions: p } = leafSurface(outline, { x: -0.01, y: 0 }, 1, 0.15);
  assert.deepEqual(p.slice(0, 3), [0, 1, 0]);
  near(p.at(-3), 0.2);
  near(p.at(-2), 0.89); // 처짐은 길이(0.2)의 0.55까지만
});

test("줄기가 반대편이면 잎도 반대로 뻗는다", () => {
  const { positions: p } = leafSurface(outline, { x: 0.21, y: 0 }, 1, 0.15);
  near(p[0], 0.2);
  near(p.at(-3), 0);
});

test("넓은 잎은 폭을 지키고, 선처럼 가는 잎은 최소 폭까지 넓힌다", () => {
  const width = (scale) => {
    const { positions: p } = leafSurface(outline.map(({ x, y }) => ({ x, y: y * scale })), { x: 0, y: 0 }, 1, 0.15);
    return Math.abs(p[5 * 9 + 2] - p[5 * 9 + 8]);
  };
  near(width(4), 0.16);
  near(width(0.5), 0.2 * 0.42);
});

test("점으로 줄어든 윤곽은 만들지 않는다", () => {
  assert.equal(leafSurface([{ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 0, y: 0 }], { x: 0, y: 0 }, 1, 0.1), null);
});

test("가장 가까운 줄기 끝을 고른다", () => {
  const tips = [{ x: 1, y: 1 }, { x: -0.02, y: 0 }];
  assert.equal(nearestStem(outline, tips), tips[1]);
});

test("줄기 밑동을 덮는 화분만 골라낸다", () => {
  const pot = [{ x: -1, y: -1 }, { x: 1, y: -1 }, { x: 1, y: 1 }, { x: -1, y: 1 }];
  assert.equal(covers(pot, { x: 0.1, y: 0 }), true);
  assert.equal(covers(outline, { x: -0.1, y: 0 }), false);
});
