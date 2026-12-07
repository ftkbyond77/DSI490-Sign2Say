"use client";
// /speak: the voice orb — a soft WebGL blob (react-three-fiber + a small noise shader) that breathes when idle, churns while the voice is
// being made, swells with the loudness of the speech, and takes the colour of the mood the face gives the voice. Display only.
import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { Bands } from "@/lib/ttsPlayer";
import { MOOD_COLORS } from "@/lib/moodColors";

export type OrbPhase = "idle" | "busy" | "speaking";

export { MOOD_COLORS };

// 3D simplex noise (Ashima Arts / Stefan Gustavson, MIT)
const NOISE = /* glsl */ `
vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}
vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}
vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}
vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}
float snoise(vec3 v){
  const vec2 C=vec2(1.0/6.0,1.0/3.0); const vec4 D=vec4(0.0,0.5,1.0,2.0);
  vec3 i=floor(v+dot(v,C.yyy)); vec3 x0=v-i+dot(i,C.xxx);
  vec3 g=step(x0.yzx,x0.xyz); vec3 l=1.0-g; vec3 i1=min(g.xyz,l.zxy); vec3 i2=max(g.xyz,l.zxy);
  vec3 x1=x0-i1+C.xxx; vec3 x2=x0-i2+C.yyy; vec3 x3=x0-D.yyy;
  i=mod289(i);
  vec4 p=permute(permute(permute(i.z+vec4(0.0,i1.z,i2.z,1.0))+i.y+vec4(0.0,i1.y,i2.y,1.0))+i.x+vec4(0.0,i1.x,i2.x,1.0));
  float n_=0.142857142857; vec3 ns=n_*D.wyz-D.xzx;
  vec4 j=p-49.0*floor(p*ns.z*ns.z); vec4 x_=floor(j*ns.z); vec4 y_=floor(j-7.0*x_);
  vec4 x=x_*ns.x+ns.yyyy; vec4 y=y_*ns.x+ns.yyyy; vec4 h=1.0-abs(x)-abs(y);
  vec4 b0=vec4(x.xy,y.xy); vec4 b1=vec4(x.zw,y.zw);
  vec4 s0=floor(b0)*2.0+1.0; vec4 s1=floor(b1)*2.0+1.0; vec4 sh=-step(h,vec4(0.0));
  vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy; vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
  vec3 p0=vec3(a0.xy,h.x); vec3 p1=vec3(a0.zw,h.y); vec3 p2=vec3(a1.xy,h.z); vec3 p3=vec3(a1.zw,h.w);
  vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));
  p0*=norm.x; p1*=norm.y; p2*=norm.z; p3*=norm.w;
  vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0); m=m*m;
  return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
}`;

const VERT = /* glsl */ `
uniform float uTime; uniform float uAmp; uniform float uBusy; uniform float uLow; uniform float uHigh; uniform float uKick;
varying vec3 vN; varying vec3 vV; varying float vD;
${NOISE}
void main(){
  float n = snoise(normal * 1.4 + vec3(0.0, uTime * 0.32, uTime * 0.18));
  float fine = snoise(normal * 3.4 - vec3(uTime * 1.1)) * (0.2 + uHigh * 1.8);
  float ripple = sin(position.y * 9.0 + uTime * 7.0) * 0.035 * uBusy;
  float cone = sin(normal.z * 10.0 - uTime * 9.0) * 0.045 * uKick;          // a ring running out from the front, like a speaker cone on a beat
  float d = n * (0.06 + uAmp * 0.30) + fine * 0.05 + ripple + cone;
  vec3 p = position * (1.0 + uLow * 0.24 + uKick * 0.10) + normal * d;   // the whole orb pushes out with the low voice and each syllable
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vD = d;
  gl_Position = projectionMatrix * mv;
}`;

const FRAG = /* glsl */ `
uniform vec3 uA; uniform vec3 uB; uniform float uAmp; uniform float uKick;
varying vec3 vN; varying vec3 vV; varying float vD;
void main(){
  vec3 n = normalize(vN), v = normalize(vV);
  vec3 L = normalize(vec3(-0.45, 0.65, 0.75));
  float diff = max(dot(n, L), 0.0);
  float f = pow(1.0 - max(dot(n, v), 0.0), 2.2);
  float spec = pow(max(dot(reflect(-L, n), v), 0.0), 28.0);
  vec3 c = mix(uA, uB, clamp(0.15 + diff * 0.75 + vD * 2.5, 0.0, 1.0));
  c += f * (0.30 + uAmp * 0.45) * mix(uB, vec3(1.0), 0.5);
  c += spec * 0.55 + f * uKick * 0.35;
  gl_FragColor = vec4(c, 1.0);
}`;

type Follow = { lv: number; low: number; mid: number; high: number; slow: number; kick: number; lastKick: number };
const follow = (x: number, target: number, dt: number, up = 35, down = 7) => x + (target - x) * (1 - Math.exp(-dt * (target > x ? up : down)));

function Blob({ phase, mood, bands, still, onLevel, onBeat }: { phase: OrbPhase; mood: string; bands: () => Bands; still: boolean;
  onLevel: (lv: number) => void; onBeat: () => void }) {
  const mesh = useRef<THREE.Mesh>(null);
  const u = useMemo(() => ({
    uTime: { value: 0 }, uAmp: { value: 0 }, uBusy: { value: 0 }, uLow: { value: 0 }, uHigh: { value: 0 }, uKick: { value: 0 },
    uA: { value: new THREE.Color(MOOD_COLORS.neutral[0]) }, uB: { value: new THREE.Color(MOOD_COLORS.neutral[1]) },
  }), []);
  const ta = useMemo(() => new THREE.Color(), []), tb = useMemo(() => new THREE.Color(), []);
  const f = useRef<Follow>({ lv: 0, low: 0, mid: 0, high: 0, slow: 0, kick: 0, lastKick: 0 });
  useFrame((_, dt) => {
    const d = Math.min(dt, 0.05), F = f.current;
    const [a, b] = MOOD_COLORS[mood] ?? MOOD_COLORS.neutral;
    ta.set(a); tb.set(b);
    u.uA.value.lerp(ta, 1 - Math.exp(-d * 3)); u.uB.value.lerp(tb, 1 - Math.exp(-d * 3));
    // the voice, followed like a speaker: fast attack, slower release; a syllable onset (level jumps over its slow average) = a beat
    const x = phase === "speaking" ? bands() : { level: 0, low: 0, mid: 0, high: 0 };
    F.lv = follow(F.lv, x.level, d); F.low = follow(F.low, x.low, d, 30, 6); F.mid = follow(F.mid, x.mid, d, 25, 6); F.high = follow(F.high, x.high, d, 40, 9);
    F.slow += (x.level - F.slow) * (1 - Math.exp(-d * 2.5));
    F.lastKick += d;
    if (x.level - F.slow > 0.13 && F.lastKick > 0.17) { F.kick = 1; F.lastKick = 0; onBeat(); }
    F.kick *= Math.exp(-d * 8);
    onLevel(F.lv);
    if (still) { u.uAmp.value = phase === "speaking" ? 0.2 : 0.02; u.uLow.value = u.uKick.value = 0; return; }
    u.uTime.value += d * (phase === "busy" ? 1.8 : 1 + F.lv * 2.2);
    const target = phase === "speaking" ? 0.08 + F.mid * 1.2 : phase === "busy" ? 0.18 : 0.03;
    u.uAmp.value += (target - u.uAmp.value) * (1 - Math.exp(-d * (phase === "speaking" ? 20 : 4)));
    u.uLow.value = Math.min(1, F.low * 1.8); u.uHigh.value = Math.min(1, F.high * 1.6); u.uKick.value = F.kick;
    u.uBusy.value += ((phase === "busy" ? 1 : 0) - u.uBusy.value) * (1 - Math.exp(-d * 4));
    if (mesh.current) { mesh.current.rotation.y += d * (0.15 + F.lv * 0.6); mesh.current.rotation.x = Math.sin(u.uTime.value * 0.2) * 0.15; }
  });
  return (
    <mesh ref={mesh}>
      <icosahedronGeometry args={[1, 32]} />
      <shaderMaterial vertexShader={VERT} fragmentShader={FRAG} uniforms={u} />
    </mesh>
  );
}

export default function VoiceOrb({ phase, mood, bands }: { phase: OrbPhase; mood: string; bands: () => Bands }) {
  const host = useRef<HTMLDivElement>(null);
  const halo = useRef<HTMLSpanElement>(null);
  const rings = useRef<HTMLSpanElement[]>([]);
  const ringN = useRef(0);
  const [visible, setVisible] = useState(true);
  const [still, setStill] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const upd = () => setStill(mq.matches);
    upd(); mq.addEventListener("change", upd);
    // no frames while the orb is off screen or the tab is hidden (battery / GPU kept for the camera)
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting && !document.hidden));
    if (host.current) io.observe(host.current);
    const vis = () => setVisible(!document.hidden);
    document.addEventListener("visibilitychange", vis);
    return () => { mq.removeEventListener("change", upd); io.disconnect(); document.removeEventListener("visibilitychange", vis); };
  }, []);
  // DOM layers behind the orb: a glow that breathes with the voice and a ring sent out on every syllable (Web Animations, no React renders)
  const onLevel = (lv: number) => {
    const h = halo.current; if (!h) return;
    h.style.transform = `scale(${(0.86 + lv * 0.42).toFixed(3)})`; h.style.opacity = (0.18 + lv * 0.75).toFixed(3);
  };
  const onBeat = () => {
    if (still) return;
    const r = rings.current[ringN.current++ % rings.current.length];
    r?.animate([{ transform: "scale(.9)", opacity: 0.7 }, { transform: "scale(1.5)", opacity: 0 }], { duration: 900, easing: "cubic-bezier(.22,1,.36,1)" });
  };
  const [ca, cb] = MOOD_COLORS[mood] ?? MOOD_COLORS.neutral;
  return (
    <div ref={host} className="orb-gl" style={{ "--orb-a": ca, "--orb-b": cb } as React.CSSProperties}>
      <span ref={halo} className="orb-halo" aria-hidden />
      {[0, 1, 2].map((i) => <span key={i} ref={(el) => { if (el) rings.current[i] = el; }} className="orb-beat" aria-hidden />)}
      <Canvas camera={{ position: [0, 0, 5.4], fov: 36 }} dpr={[1, 1.75]} frameloop={visible ? "always" : "never"}
        gl={{ antialias: true, alpha: true, powerPreference: "low-power" }} fallback={<div className="orb-css" />}>
        <Blob phase={phase} mood={mood} bands={bands} still={still} onLevel={onLevel} onBeat={onBeat} />
      </Canvas>
    </div>
  );
}
