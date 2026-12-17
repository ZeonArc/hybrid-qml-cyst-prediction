/** Client-side checks for early feedback. The backend remains the authority (magic bytes, size, decode). */
export const DEFAULT_MAX_MB = 10

export interface FileCheck {
  ok: boolean
  message?: string
}

const IMAGE_TYPES = ['image/png', 'image/jpeg']
const IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg']

export function isDicom(file: File): boolean {
  return file.name.toLowerCase().endsWith('.dcm') || file.type === 'application/dicom'
}

export function validateFile(file: File, maxMb: number, allowDicom: boolean): FileCheck {
  const name = file.name.toLowerCase()
  const okType =
    IMAGE_TYPES.includes(file.type) ||
    IMAGE_EXTENSIONS.some((ext) => name.endsWith(ext)) ||
    (allowDicom && isDicom(file))
  if (!okType) {
    return {
      ok: false,
      message: `Unsupported file type. Use PNG or JPEG${allowDicom ? ' (DICOM .dcm is also accepted)' : ''}.`,
    }
  }
  if (file.size === 0) return { ok: false, message: 'The file is empty.' }
  if (file.size > maxMb * 1024 * 1024) {
    return {
      ok: false,
      message: `File is ${formatBytes(file.size)}; the maximum is ${maxMb} MB.`,
    }
  }
  return { ok: true }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}
