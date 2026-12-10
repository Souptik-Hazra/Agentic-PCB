import { useState } from 'react';
import Dashboard from './views/Dashboard';
import Detection from './views/Detection';
import CircuitBackground from './components/CircuitBackground';
import Navbar from './components/Navbar';
import Footer from './components/Footer';

export default function App() {
  const [activePage, setActivePage] = useState('Detection');

  return (
    <div className="pcb-app">
      <CircuitBackground />
      <Navbar activePage={activePage} onPageChange={setActivePage} />

      <main className="pcb-main">
        <div className="main-container">
          {activePage === 'Dashboard' && <Dashboard />}
          {activePage === 'Detection' && <Detection />}
        </div>
      </main>

      <Footer />
    </div>
  );
}