// 360° 사진 위에 가구를 합성하는 화면.
// 가구는 floorplan_3d.js의 SVG 돌출을 그대로 쓰고, 여기서는 사진과 좌표·빛·그림자를 맞춘다.
import * as THREE from "three";
import { RGBELoader } from "three/addons/loaders/RGBELoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { buildSolid } from "./floorplan_3d.js";
import { clampToRoom, floorPoint, halfExtents, placeInRoom, restsOn, roomFromCorners, } from "./panorama_math.js";
const LIGHT_HEIGHT = 2.1;
/** 가구 하나를 이루는 여러 도형을 표면이 같은 것끼리 하나로 합쳐 그리기 횟수를 줄인다 */
function mergeByMaterial(solid) {
    solid.updateMatrixWorld(true);
    const buckets = new Map();
    solid.traverse((node) => {
        if (!(node instanceof THREE.Mesh))
            return;
        const source = node.material;
        const geometry = node.geometry.index ? node.geometry.toNonIndexed() : node.geometry.clone();
        geometry.applyMatrix4(node.matrixWorld);
        geometry.clearGroups();
        // 색만 다른 도형도 합치려고 색을 정점에 옮긴다
        const count = geometry.attributes.position.count;
        const colors = new Float32Array(count * 3);
        for (let i = 0; i < count; i += 1)
            source.color.toArray(colors, i * 3);
        geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        const key = `${source.roughness}|${source.opacity}`;
        const bucket = buckets.get(key);
        if (bucket)
            bucket.geometries.push(geometry);
        else {
            const material = source.clone();
            material.color.set("#ffffff");
            material.vertexColors = true;
            buckets.set(key, { material, geometries: [geometry] });
        }
        node.geometry.dispose();
        source.dispose();
    });
    const merged = new THREE.Group();
    buckets.forEach(({ material, geometries }) => {
        const mesh = new THREE.Mesh(mergeGeometries(geometries), material);
        mesh.castShadow = material.opacity > 0.5;
        mesh.receiveShadow = true;
        merged.add(mesh);
        geometries.forEach((g) => g.dispose());
    });
    return merged;
}
/** 물체와 바닥이 닿는 곳의 옅은 어둠. 조명 그림자만으로는 가구가 떠 보인다 */
function contactTexture() {
    const size = 128;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(size, size);
    const edge = (t) => THREE.MathUtils.smoothstep(Math.min(t, 1 - t), 0, 0.16);
    for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
            image.data[(y * size + x) * 4 + 3] = 255 * edge(x / (size - 1)) * edge(y / (size - 1));
        }
    }
    ctx.putImageData(image, 0, 0);
    return new THREE.CanvasTexture(canvas);
}
/** 바닥에 닿는 부분의 범위. 화분처럼 위가 넓은 물체는 가로·깊이로 어둠을 깔면 너무 크다 */
function floorContact(group) {
    const box = new THREE.Box3();
    const point = new THREE.Vector3();
    group.updateMatrixWorld(true);
    group.traverse((node) => {
        if (!(node instanceof THREE.Mesh))
            return;
        const position = node.geometry.attributes.position;
        for (let i = 0; i < position.count; i += 1) {
            point.fromBufferAttribute(position, i).applyMatrix4(node.matrixWorld);
            if (point.y < 0.05)
                box.expandByPoint(point);
        }
    });
    return box;
}
/** 픽셀 밝기를 읽는 함수. HDR이 없으면(올린 사진) 배경 사진을 줄여서 읽는다 */
function lightReader(texture) {
    const luminance = (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if (texture instanceof THREE.DataTexture) {
        const { data, width, height } = texture.image;
        const half = THREE.DataUtils.fromHalfFloat;
        return { width, height, at: (i) => luminance(half(data[i]), half(data[i + 1]), half(data[i + 2])) };
    }
    const canvas = document.createElement("canvas");
    const width = canvas.width = 512;
    const height = canvas.height = 256;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(texture.image, 0, 0, width, height);
    const { data } = ctx.getImageData(0, 0, width, height);
    return { width, height, at: (i) => luminance(data[i], data[i + 1], data[i + 2]) };
}
/** 사진에서 가장 밝은 1%의 평균 방향. 창이나 조명이 있는 쪽이다 */
function brightestDirection(texture) {
    const { width, height, at } = lightReader(texture);
    const step = 4;
    const samples = [];
    for (let y = 0; y < height; y += step) {
        for (let x = 0; x < width; x += step)
            samples.push({ light: at((y * width + x) * 4), x, y });
    }
    samples.sort((a, b) => b.light - a.light);
    const sum = new THREE.Vector3();
    samples.slice(0, Math.ceil(samples.length * 0.01)).forEach(({ light, x, y }) => {
        const theta = (x / width - 0.5) * 2 * Math.PI;
        const up = (0.5 - y / height) * Math.PI;
        const weight = light * Math.cos(up); // 극지방 픽셀은 실제로 더 좁은 각도다
        sum.add(new THREE.Vector3(Math.cos(theta) * Math.cos(up), Math.sin(up), Math.sin(theta) * Math.cos(up)).multiplyScalar(weight));
    });
    return sum.normalize();
}
class Panorama360 {
    host;
    cameraHeight;
    raw;
    renderer = new THREE.WebGLRenderer({ antialias: true });
    camera = new THREE.PerspectiveCamera(75, 1, 0.05, 100);
    /** 측정용: 지금까지 그린 횟수 */
    frames = 0;
    onHover = () => { };
    onSelect = () => { };
    scene = new THREE.Scene();
    roomGroup = new THREE.Group();
    room;
    items = [];
    raycaster = new THREE.Raycaster();
    guide;
    selected = null;
    outline;
    onCorner;
    yaw = 0;
    pitch = -0.32;
    queued = false;
    /** raw는 최적화 전 상태(항상 그리기, 도형 안 합치기)로 돌려 수치를 비교할 때 쓴다 */
    constructor(host, cameraHeight, raw) {
        this.host = host;
        this.cameraHeight = cameraHeight;
        this.raw = raw;
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.renderer.shadowMap.autoUpdate = raw;
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
        host.appendChild(this.renderer.domElement);
        this.camera.position.set(0, cameraHeight, 0);
        this.camera.rotation.order = "YXZ";
        this.scene.add(this.roomGroup);
        this.bindEvents();
        new ResizeObserver(() => this.resize()).observe(host);
        this.resize();
    }
    /** 배경 사진만 띄운다. 돌려주는 값은 조명을 계산할 그림이다 */
    async loadPhoto(imageUrl, hdrUrl) {
        const [photo, hdr] = await Promise.all([
            new THREE.TextureLoader().loadAsync(imageUrl),
            hdrUrl ? new RGBELoader().loadAsync(hdrUrl) : null,
        ]);
        photo.colorSpace = THREE.SRGBColorSpace;
        photo.mapping = THREE.EquirectangularReflectionMapping;
        // 배경 사진은 이미 톤 매핑이 끝난 그림이다. scene.background는 톤 매핑하지 않는다
        this.scene.background = photo;
        this.requestRender();
        return hdr ?? photo;
    }
    /** 사진 속 커튼 자리에 보이지 않는 벽을 세운다. 색은 안 칠하고 깊이만 남겨서, 뒤로 간 가구 대신 사진이 보인다 */
    addOccluders(hems) {
        const top = 2.6;
        const strips = hems.map((hem) => {
            const points = hem.map((point) => floorPoint(point, this.cameraHeight));
            const positions = points.slice(1).flatMap(([bx, bz], i) => {
                const [ax, az] = points[i];
                return [ax, 0, az, bx, 0, bz, bx, top, bz, ax, 0, az, bx, top, bz, ax, top, az];
            });
            return new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
        });
        if (!strips.length)
            return;
        const wall = new THREE.Mesh(mergeGeometries(strips), new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide }));
        wall.renderOrder = -1; // 가구보다 먼저 깊이를 남겨야 가려진다
        this.scene.add(wall);
    }
    furnish(room, light, data) {
        this.room = room;
        this.roomGroup.rotation.y = room.yaw;
        this.yaw = room.yaw;
        if (this.camera.aspect < 1) {
            // 세로로 긴 휴대폰은 좌우가 좁아 창만 보인다. 넓게, 더 내려다보며 시작한다
            this.camera.fov = 90;
            this.pitch = -0.62;
        }
        this.guide = this.makeGuide();
        this.roomGroup.add(this.guide);
        const direction = brightestDirection(light);
        light.mapping = THREE.EquirectangularReflectionMapping;
        const pmrem = new THREE.PMREMGenerator(this.renderer);
        this.scene.environment = pmrem.fromEquirectangular(light).texture;
        pmrem.dispose();
        // HDR은 창이 아주 밝아 흰 가구가 사진 속 벽보다 하얗게 뜬다. 일반 사진은 이미 어두워 그대로 쓴다
        const fill = light === this.scene.background ? 1 : 0.45;
        if (light !== this.scene.background)
            light.dispose();
        this.addWindowLight(direction);
        this.addFloor();
        this.addFurniture(data);
        this.items.forEach(({ group }) => group.traverse((node) => {
            const material = node.material;
            [material].flat().forEach((m) => { if (m instanceof THREE.MeshStandardMaterial)
                m.envMapIntensity = fill; });
        }));
        this.renderer.shadowMap.needsUpdate = true;
        if (this.raw)
            this.loop();
        else
            this.requestRender();
    }
    /** 사진 속 방과 계산한 방이 맞는지 눈으로 확인하는 1m 격자와 벽 바닥선 */
    makeGuide() {
        const { left, right, front, back } = this.room;
        const points = [];
        const line = (x1, z1, x2, z2) => points.push(new THREE.Vector3(x1, 0.003, z1), new THREE.Vector3(x2, 0.003, z2));
        for (let x = left; x < right; x += 1)
            line(x, front, x, back);
        for (let z = front; z < back; z += 1)
            line(left, z, right, z);
        line(right, front, right, back);
        line(left, back, right, back);
        const guide = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: "#ff5a1f", toneMapped: false }));
        guide.visible = false;
        return guide;
    }
    addWindowLight(direction) {
        // 방향은 사진에서 구하고, 거리는 창 쪽 벽까지로 둔다. 창 전체에서 들어오는 빛을
        // 점 하나로 줄인 것이라 높이는 창 위쪽으로 정했다(낮으면 그림자가 끝없이 길어진다)
        const flat = new THREE.Vector3(direction.x, 0, direction.z).normalize().multiplyScalar(-this.room.front);
        const light = new THREE.SpotLight("#fff4e6", 5, 0, 1.25, 0.6, 1.6);
        light.position.set(flat.x, LIGHT_HEIGHT, flat.z);
        light.target.position.set(-flat.x * 0.2, 0, -flat.z * 0.2);
        light.castShadow = true;
        light.shadow.mapSize.set(1024, 1024);
        light.shadow.radius = 6;
        light.shadow.bias = -0.0006;
        light.shadow.normalBias = 0.02;
        light.shadow.camera.near = 0.1;
        light.shadow.camera.far = 2 * Math.hypot(this.room.right - this.room.left, this.room.back - this.room.front) + LIGHT_HEIGHT;
        this.scene.add(light, light.target);
    }
    /** 바닥은 사진에 이미 있으므로 그림자만 받는 투명한 판을 깐다 */
    addFloor() {
        const { left, right, front, back } = this.room;
        const floor = new THREE.Mesh(new THREE.PlaneGeometry(right - left, back - front), new THREE.ShadowMaterial({ opacity: 0.55 }));
        floor.rotation.x = -Math.PI / 2;
        floor.position.set((left + right) / 2, 0, (front + back) / 2);
        floor.receiveShadow = true;
        this.roomGroup.add(floor);
    }
    addFurniture(data) {
        const contact = contactTexture();
        data.objects.forEach((obj) => {
            // 창·에어컨·붙박이장은 이사할 때 두고 가고, 천장에 매단 조명은 사진 속 천장과 맞출 수 없다
            if (obj.wall_mounted || obj.label.includes("붙박이") || obj.base_m > 1 || !obj.art3d)
                return;
            const solid = buildSolid(obj);
            if (!solid)
                return;
            const group = new THREE.Group();
            group.add(this.raw ? solid : mergeByMaterial(solid));
            const contactBox = floorContact(group);
            if (obj.base_m < 0.05 && obj.height_m > 0.05 && !contactBox.isEmpty()) {
                const size = contactBox.getSize(new THREE.Vector3());
                const center = contactBox.getCenter(new THREE.Vector3());
                const shade = new THREE.Mesh(new THREE.PlaneGeometry(size.x * 1.18, size.z * 1.18), new THREE.MeshBasicMaterial({ map: contact, color: 0, transparent: true, opacity: 0.75, depthWrite: false }));
                shade.rotation.x = -Math.PI / 2;
                shade.position.set(center.x, 0.002, center.z);
                shade.raycast = () => { }; // 가구보다 넓어서 그대로 두면 옆 바닥을 눌러도 가구가 잡힌다
                group.add(shade);
            }
            const [x, z] = placeInRoom(obj, data.room, this.room);
            group.position.set(x, obj.base_m, z);
            group.rotation.y = -THREE.MathUtils.degToRad(obj.rotation_deg);
            this.roomGroup.add(group);
            this.items.push({ obj, group });
        });
    }
    get furnitureCount() {
        return this.items.length;
    }
    /** 끌지 않고 누른 바닥을 모서리로 받는다 */
    pickCorners(onCorner) {
        this.renderer.domElement.style.cursor = "crosshair";
        this.onCorner = (point) => {
            const [x, z] = floorPoint(point, this.cameraHeight);
            const size = Math.hypot(x, this.cameraHeight, z) * 0.012; // 멀어도 같은 크기로 보이게
            const dot = new THREE.Mesh(new THREE.SphereGeometry(size), new THREE.MeshBasicMaterial({ color: "#ff5a1f", toneMapped: false }));
            dot.position.set(x, 0, z);
            this.scene.add(dot);
            this.requestRender();
            onCorner(point);
        };
    }
    select(item) {
        if (item === this.selected)
            return;
        this.outline?.removeFromParent();
        this.outline?.geometry.dispose();
        this.selected = item;
        if (item) {
            const { w_m, d_m, height_m } = item.obj;
            this.outline = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w_m, height_m, d_m)), new THREE.LineBasicMaterial({ color: "#ff5a1f", toneMapped: false }));
            this.outline.position.y = height_m / 2;
            this.outline.raycast = () => { };
            item.group.add(this.outline);
        }
        this.requestRender();
        this.onSelect(item && item.obj);
    }
    /** 이 가구 위에 올려 둔 물건. 협탁을 옮기면 위의 조명도 따라간다 */
    riders(item) {
        const at = ({ obj, group }) => ({ obj, x: group.position.x, z: group.position.z });
        return this.items.filter((other) => other !== item && restsOn(at(other), at(item)));
    }
    /** 고른 가구를 위에서 봐서 시계방향으로 90° 돌린다. 벽을 뚫게 되면 방 안으로 민다 */
    rotateSelected() {
        if (!this.selected)
            return;
        const { obj, group } = this.selected;
        const riders = this.riders(this.selected);
        const from = group.position.clone();
        const turn = (item) => {
            item.obj.rotation_deg = (item.obj.rotation_deg + 90) % 360;
            item.group.rotation.y = -THREE.MathUtils.degToRad(item.obj.rotation_deg);
        };
        turn(this.selected);
        const [x, z] = clampToRoom(from.x, from.z, halfExtents(obj), this.room);
        group.position.set(x, obj.base_m, z);
        riders.forEach((rider) => {
            const p = rider.group.position;
            turn(rider);
            p.set(x - (p.z - from.z), p.y, z + (p.x - from.x));
        });
        this.renderer.shadowMap.needsUpdate = true;
        this.requestRender();
    }
    toggleGuide() {
        if (!this.guide)
            return false;
        this.guide.visible = !this.guide.visible;
        this.requestRender();
        return this.guide.visible;
    }
    look(yaw, pitch, fov = this.camera.fov) {
        this.yaw = yaw;
        this.pitch = THREE.MathUtils.clamp(pitch, -1.45, 1.45);
        this.camera.fov = THREE.MathUtils.clamp(fov, 35, 90);
        this.requestRender();
    }
    /** 여러 번 불러도 다음 화면에 한 번만 그린다 */
    requestRender() {
        if (this.raw || this.queued)
            return;
        this.queued = true;
        requestAnimationFrame(() => {
            this.queued = false;
            this.render();
        });
    }
    render() {
        this.camera.rotation.set(this.pitch, this.yaw, 0);
        this.camera.updateProjectionMatrix();
        this.renderer.render(this.scene, this.camera);
        this.frames += 1;
    }
    loop() {
        this.render();
        requestAnimationFrame(() => this.loop());
    }
    resize() {
        const { clientWidth: w, clientHeight: h } = this.host;
        if (!w || !h)
            return;
        this.renderer.setSize(w, h);
        this.camera.aspect = w / h;
        this.requestRender();
    }
    aim(event) {
        const box = this.renderer.domElement.getBoundingClientRect();
        this.raycaster.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.camera);
    }
    pick() {
        const hit = this.raycaster.intersectObjects(this.items.map((i) => i.group), true)[0];
        if (!hit)
            return null;
        return this.items.find(({ group }) => {
            for (let node = hit.object; node; node = node.parent)
                if (node === group)
                    return true;
            return false;
        }) ?? null;
    }
    /** 시선이 가구 높이의 수평면과 만나는 점(방 좌표) */
    pointAt(height) {
        const point = this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -height), new THREE.Vector3());
        return point && this.roomGroup.worldToLocal(point);
    }
    bindEvents() {
        const canvas = this.renderer.domElement;
        canvas.style.touchAction = "none";
        let drag = null;
        let pressed = { x: 0, y: 0 };
        const touches = new Map();
        let spread = 0; // 두 손가락 사이 거리. 0이면 확대 중이 아니다
        const measure = () => {
            const [a, b] = [...touches.values()];
            return Math.hypot(a.x - b.x, a.y - b.y);
        };
        canvas.addEventListener("pointerdown", (event) => {
            touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
            canvas.setPointerCapture(event.pointerId);
            if (touches.size === 2) {
                drag = null;
                spread = measure();
            }
            if (touches.size > 1)
                return;
            spread = 0;
            pressed = { x: event.clientX, y: event.clientY };
            this.aim(event);
            const item = this.pick();
            if (item)
                this.select(item);
            const hitY = item ? this.raycaster.intersectObject(item.group, true)[0].point.y : 0;
            const start = item ? this.pointAt(hitY) : null;
            drag = { x: event.clientX, y: event.clientY, item, riders: item ? this.riders(item) : [], height: hitY, offset: item && start ? item.group.position.clone().sub(start) : null };
        });
        canvas.addEventListener("pointermove", (event) => {
            if (touches.has(event.pointerId))
                touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
            if (spread) {
                if (touches.size !== 2)
                    return;
                const next = Math.max(measure(), 1);
                this.look(this.yaw, this.pitch, this.camera.fov * (spread / next));
                spread = next;
                return;
            }
            if (!drag) {
                if (this.onCorner)
                    return;
                this.aim(event);
                const item = this.pick();
                canvas.style.cursor = item ? "move" : "grab";
                this.onHover(item && item.obj);
                return;
            }
            if (drag.item && drag.offset) {
                this.aim(event);
                const point = this.pointAt(drag.height);
                if (!point)
                    return;
                const { obj, group } = drag.item;
                const [x, z] = clampToRoom(point.x + drag.offset.x, point.z + drag.offset.z, halfExtents(obj), this.room);
                const [dx, dz] = [x - group.position.x, z - group.position.z];
                [drag.item, ...drag.riders].forEach((moved) => {
                    moved.group.position.x += dx;
                    moved.group.position.z += dz;
                });
                this.renderer.shadowMap.needsUpdate = true;
                this.requestRender();
                return;
            }
            // 사진을 손으로 끄는 것처럼 화면 이동량과 시야각을 맞춘다
            const perPixel = THREE.MathUtils.degToRad(this.camera.fov) / this.host.clientHeight;
            this.look(this.yaw + (event.clientX - drag.x) * perPixel, this.pitch + (event.clientY - drag.y) * perPixel);
            drag.x = event.clientX;
            drag.y = event.clientY;
        });
        const end = (event) => {
            drag = null;
            touches.delete(event.pointerId);
        };
        canvas.addEventListener("pointerup", (event) => {
            const onFurniture = Boolean(drag?.item);
            end(event);
            if (spread)
                return; // 확대하던 손가락을 떼는 것은 누르기가 아니다
            if (Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) > 4)
                return;
            if (!this.onCorner) {
                if (!onFurniture)
                    this.select(null);
                return;
            }
            this.aim(event);
            const { x, y, z } = this.raycaster.ray.direction;
            const v = 0.5 - Math.asin(y) / Math.PI;
            if (v > 0.51)
                this.onCorner([(0.5 + Math.atan2(z, x) / (2 * Math.PI)) % 1, v]);
        });
        canvas.addEventListener("pointercancel", end);
        canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            this.look(this.yaw, this.pitch, this.camera.fov + event.deltaY * 0.03);
        }, { passive: false });
    }
}
const CORNER_STEPS = [
    "1/4 창이 있는 벽(또는 정면 벽)의 왼쪽 아래 모서리를 누르세요. 끌면 둘러볼 수 있습니다.",
    "2/4 같은 벽의 오른쪽 아래 모서리를 누르세요.",
    "3/4 오른쪽으로 계속 돌아 다음 바닥 모서리를 누르세요.",
    "4/4 오른쪽으로 계속 돌아 마지막 바닥 모서리를 누르세요.",
];
/** 네 모서리를 받으면 서버에 저장한다. 저장이 끝나면 가구가 놓인 화면이 새로 열린다 */
function askCorners(viewer, cameraHeight, status) {
    const form = document.getElementById("panorama360Corners");
    const corners = [];
    status.textContent = CORNER_STEPS[0];
    viewer.pickCorners((point) => {
        if (corners.length === 4)
            return;
        corners.push(point);
        if (corners.length < 4) {
            status.textContent = CORNER_STEPS[corners.length];
        }
        else if (roomFromCorners({ cameraHeight, corners })) {
            status.textContent = "가구를 놓는 중…";
            form.elements.namedItem("corners").value = JSON.stringify(corners);
            form.submit();
        }
        else {
            status.textContent = "네 점이 방 모양이 되지 않습니다. 새로고침한 뒤 창 쪽 벽 왼쪽부터 오른쪽으로 돌며 찍어 주세요.";
        }
    });
}
async function init() {
    const host = document.getElementById("panorama360Box");
    const status = document.getElementById("panorama360Status");
    if (!host || !status)
        return;
    try {
        const page = JSON.parse(document.getElementById("panorama360Data").textContent);
        const viewer = new Panorama360(host, page.camera_height, new URLSearchParams(location.search).has("raw"));
        // 자동 브라우저 테스트가 뷰어에 접근할 수 있게 DOM 속성으로만 남긴다
        host.__viewer = viewer;
        const light = await viewer.loadPhoto(page.image, page.hdr ?? undefined);
        const room = page.corners && roomFromCorners({ cameraHeight: page.camera_height, corners: page.corners });
        if (!room) {
            askCorners(viewer, page.camera_height, status);
            host.dataset.ready = "true";
            return;
        }
        const inline = document.getElementById("panorama360Scene");
        const data = inline
            ? JSON.parse(inline.textContent ?? "")
            : await (await fetch(host.dataset.sampleUrl)).json();
        viewer.addOccluders(page.occluders);
        viewer.furnish(room, light, data);
        const size = `방 크기 약 ${(room.right - room.left).toFixed(1)}m × ${(room.back - room.front).toFixed(1)}m.`;
        let help = viewer.furnitureCount
            ? `${size} 끌어서 둘러보고, 가구를 누르면 옮기거나 돌릴 수 있습니다.`
            : "놓을 수 있는 가구가 없습니다. 배치 확인 화면에서 가구 그림이 만들어졌는지 확인해 주세요.";
        status.textContent = help;
        viewer.onHover = (obj) => {
            status.textContent = obj
                ? `${obj.label}: 가로 ${obj.w_m.toFixed(2)}m × 깊이 ${obj.d_m.toFixed(2)}m × 높이 ${obj.height_m.toFixed(2)}m`
                : help;
        };
        const idle = help;
        const rotate = document.getElementById("panorama360Rotate");
        viewer.onSelect = (obj) => {
            if (rotate)
                rotate.disabled = !obj;
            help = obj ? `고른 가구: ${obj.label}. 끌어서 옮기고, 회전 버튼이나 R 키로 90° 돌립니다.` : idle;
            status.textContent = help;
        };
        rotate?.addEventListener("click", () => viewer.rotateSelected());
        window.addEventListener("keydown", (event) => {
            // 한글 자판에서도 되게 글자 대신 자판 위치로 본다. 새로고침(⌘R)은 건드리지 않는다
            if (event.code !== "KeyR" || event.metaKey || event.ctrlKey || event.altKey || event.target instanceof HTMLInputElement)
                return;
            viewer.rotateSelected();
        });
        const button = document.getElementById("panorama360Guide");
        button?.addEventListener("click", () => {
            const on = viewer.toggleGuide();
            button.classList.toggle("active", on);
            button.setAttribute("aria-pressed", String(on));
        });
        host.dataset.ready = "true";
    }
    catch (error) {
        console.error("[panorama] 화면을 열지 못했습니다:", error);
        status.textContent = "360° 화면을 열지 못했습니다. WebGL을 지원하는 브라우저인지 확인해 주세요.";
    }
}
void init();
