import { createRoot } from 'react-dom/client';
import { CoreFeaturesSection } from './CoreFeaturesSection';
import './showcase.css';

const mount = document.getElementById('stepwise-showcase');
if (mount) {
  const workspace = document.getElementById('writing-workspace');
  const root = createRoot(mount);
  function openWorkspace() {
    mount!.hidden = true;
    workspace?.classList.remove('showcase-waiting');
    window.history.replaceState(null, '', '#writing-workspace');
    window.scrollTo({ top: 0 });
    document.getElementById('prompt')?.focus({ preventScroll: true });
    root.unmount();
  }
  if (window.location.hash === '#writing-workspace') openWorkspace();
  else {
    workspace?.classList.add('showcase-waiting');
    root.render(<CoreFeaturesSection onOpen={openWorkspace} />);
  }
}
