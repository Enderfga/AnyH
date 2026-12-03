export function asset(path: string): string {
  if (/^(https?:|data:)/.test(path)) return path;
  return `${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path.replace(/^\//, '')}`;
}
export function media(path: string): string {
  const origin = import.meta.env.PUBLIC_MEDIA_BASE;
  // PUBLIC_MEDIA_FLAT: every media file under one directory, its path folded into its name (preview hosting); a value other than 1 is the name prefix
  const flat = import.meta.env.PUBLIC_MEDIA_FLAT;
  if (flat && path.startsWith('media/')) return asset((flat === '1' ? 'a2f-' : flat) + path.slice(6).replace(/\//g, '--'));
  if (origin && path.startsWith('media/')) return `${origin.replace(/\/$/, '')}/${path.slice(6)}`;
  return asset(path);
}
