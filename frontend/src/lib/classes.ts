import type { ClassKind, ScanTypeInfo } from '@/types/prediction'

/**
 * Visual identity of classes. Colour encodes meaning, not decoration: cystic findings are fluid blue,
 * solid lesions are warm, normal tissue is neutral graphite. Each scan type declares the kind of every
 * class (backend/scan_types.py), so a new dataset needs no frontend change.
 */
export interface ClassMeta {
  name: string // display name exactly as returned by the API
  short: string
  color: string
  kind: ClassKind
}

const KIND_COLOR: Record<ClassKind, string> = {
  normal: 'var(--normal)',
  cyst: 'var(--cyst)',
  solid: 'var(--tumor)',
}

/** Fallback for the original kidney CT model when the scan-type list has not loaded yet. */
const KIDNEY: ClassMeta[] = [
  { name: 'Normal Tissue', short: 'Normal', color: KIND_COLOR.normal, kind: 'normal' },
  { name: 'Cystic Lesion (Cyst)', short: 'Cyst', color: KIND_COLOR.cyst, kind: 'cyst' },
  { name: 'Solid Mass / Tumor', short: 'Tumour', color: KIND_COLOR.solid, kind: 'solid' },
]

export function classList(scan: ScanTypeInfo | null | undefined): ClassMeta[] {
  if (!scan) return KIDNEY
  return scan.classes.map((name, i) => {
    const kind = scan.kinds[i] ?? 'solid'
    return { name, short: scan.short_names[i] ?? name, color: KIND_COLOR[kind], kind }
  })
}

export function classMeta(name: string, index?: number, scan?: ScanTypeInfo | null): ClassMeta {
  const list = classList(scan)
  return (
    list.find((c) => c.name === name) ??
    (index !== undefined ? list[index] : undefined) ?? { name, short: name, color: 'var(--graphite)', kind: 'solid' }
  )
}

export const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`
